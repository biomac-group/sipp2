import json
import os
import shutil
import socket
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .sipp_web_pipeline import run_sipp_web_pipeline
from .smpl_input import ensure_hit_pkl


JOBS_DIR = Path(os.getenv("JOBS_DIR", "/data/jobs"))
REFERENCE_OSIM = Path(
    os.getenv(
        "REFERENCE_OSIM",
        "/data/reference/data/resources/unscaled_generic.osim",
    )
)
REFERENCE_DIR = Path(os.getenv("REFERENCE_DIR", "/data/reference"))

PICTURE_GPU_SOCKET = Path(
    os.getenv(
        "PICTURE_GPU_SOCKET",
        "/gpu_runtime/picture_gpu.sock",
    )
)
PICTURE_SERVICE_STATUS = PICTURE_GPU_SOCKET.parent / "picture_service.json"
# The service rewrites its status file every 30 s.
PICTURE_SERVICE_STALE_SECONDS = 120


def picture_service_state() -> dict[str, Any]:
    """
    Return the picture service's published state.

    'state' is 'ready' only when the service is running, has its checkpoint
    and has fetched its weights. 'device' is 'cuda' or 'cpu'.
    """
    not_installed = {
        "state": "not_installed",
        "message": (
            "Picture modes are not set up on this server "
            "(the picture service is not running)."
        ),
    }

    if not PICTURE_GPU_SOCKET.exists():
        return not_installed

    try:
        state = json.loads(PICTURE_SERVICE_STATUS.read_text())
        heartbeat = datetime.fromisoformat(state["heartbeat"])
    except (OSError, ValueError, KeyError, TypeError):
        return not_installed

    age = (datetime.now(timezone.utc) - heartbeat).total_seconds()

    if age > PICTURE_SERVICE_STALE_SECONDS:
        return not_installed

    return state


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable."""
    raw = os.getenv(name)

    if raw is None:
        return default

    return raw.strip().lower() in {"1", "true", "yes", "on"}


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def read_status(job_id: str) -> dict[str, Any]:
    path = status_path(job_id)

    if not path.exists():
        raise FileNotFoundError(f"Job status file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise TypeError(f"Job status must be a JSON object: {path}")

    return data


def write_status(job_id: str, status: dict[str, Any]) -> None:
    """
    Write status.json atomically so the frontend never reads a partially
    written file while the worker is updating progress.
    """
    path = status_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)

    status["updated_at"] = utc_now_iso()

    temporary_path = path.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(status, file, indent=2, ensure_ascii=False)

    temporary_path.replace(path)


def add_step(
    job_id: str,
    status: dict[str, Any],
    step: str,
    progress: int,
) -> None:
    """
    Add a processing step to the frontend timeline.

    The latest status is read again before updating it because the scientific
    pipeline can also update status.json between stages.
    """
    latest = read_status(job_id)

    latest["status"] = "processing"
    latest["current_step"] = step
    # Never move the bar backwards: the modes share stages whose nominal
    # percentages overlap (e.g. a picture stage before the SIPP pipeline).
    previous = int(latest.get("progress") or 0)
    latest["progress"] = max(previous, min(int(progress), 100))

    steps = latest.setdefault("steps", [])

    if not steps or steps[-1] != step:
        steps.append(step)

    write_status(job_id, latest)

    # Keep the caller's dictionary synchronized with the saved status.
    status.clear()
    status.update(latest)


def create_package(output_dir: Path) -> Path:
    """
    Create outputs/result_package.zip without including the ZIP inside itself.

    All real output files and nested output folders are included. Temporary
    files, macOS metadata, and an older result package are excluded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    package_path = output_dir / "result_package.zip"
    temporary_package = output_dir / "result_package.zip.tmp"

    for path in (package_path, temporary_package):
        if path.exists():
            path.unlink()

    excluded_names = {
        "result_package.zip",
        "result_package.zip.tmp",
        ".DS_Store",
    }

    files_to_package = sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.name not in excluded_names
        and not path.name.endswith(".tmp")
    )

    if not files_to_package:
        raise FileNotFoundError(
            f"No output files were available to package in {output_dir}"
        )

    with zipfile.ZipFile(
        temporary_package,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for source in files_to_package:
            archive.write(
                source,
                arcname=str(source.relative_to(output_dir)),
            )

    temporary_package.replace(package_path)
    return package_path


def create_placeholder_step_images(output_dir: Path) -> None:
    """
    Create fallback UI preview images only when real preview files are absent.

    The scientific pipeline already creates real alignment meshes and reports.
    These placeholders remain only for frontend sections that still expect PNG
    previews.
    """
    preview_dir = output_dir / "step_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    source_image = REFERENCE_DIR / "visabstract.png"

    if not source_image.exists():
        return

    names = [
        "01_input.png",
        "02_smpl_skel.png",
        "03_hit_tissue_estimation.png",
        "04_segmentation.png",
        "05_opensim_output.png",
    ]

    for name in names:
        destination = preview_dir / name

        if not destination.exists():
            shutil.copy2(source_image, destination)


def validate_subject_inputs(status: dict[str, Any]) -> tuple[str, float]:
    """
    Read and validate the subject parameters saved by the backend.

    Gender selects the corresponding HIT and SKEL models. Body mass is used
    to normalize the estimated body-segment inertial parameters.
    """
    gender = str(status.get("gender", "")).lower().strip()

    try:
        body_mass_kg = float(status.get("body_mass_kg"))
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Missing or invalid body_mass_kg in job status."
        ) from error

    if gender not in {"female", "male"}:
        raise ValueError(
            "Missing or invalid gender in job status. "
            "Expected 'female' or 'male'."
        )

    if not 20 <= body_mass_kg <= 300:
        raise ValueError(
            "Body mass in job status must be between 20 and 300 kg."
        )

    return gender, body_mass_kg


def run_mock_fallback(
    job_id: str,
    status: dict[str, Any],
) -> None:
    """
    Fallback processor for modes that are not scientifically integrated yet.

    These modes currently return the reference OpenSim model and are clearly
    marked as fallback results in processing_log.json.
    """
    current_job = job_dir(job_id)
    output_dir = current_job / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    add_step(job_id, status, "Running fallback processor", 30)

    output_model = output_dir / "personalized_model.osim"

    if not REFERENCE_OSIM.exists():
        raise FileNotFoundError(
            f"Reference OpenSim model not found: {REFERENCE_OSIM}"
        )

    shutil.copy2(REFERENCE_OSIM, output_model)

    processing_log = {
        "job_id": job_id,
        "mode": status.get("mode"),
        "gender": status.get("gender"),
        "body_mass_kg": status.get("body_mass_kg"),
        "processor": "fallback_processor",
        "scientifically_personalized": False,
        "note": (
            "This processing mode is not connected to the real SIPP "
            "pipeline yet. The returned model is the configured reference "
            "OpenSim model."
        ),
        "created_at": utc_now_iso(),
        "status": "completed",
        "outputs": {
            "opensim_model": str(output_model),
        },
    }

    processing_log_path = output_dir / "processing_log.json"

    with processing_log_path.open("w", encoding="utf-8") as file:
        json.dump(
            processing_log,
            file,
            indent=2,
            ensure_ascii=False,
        )

    create_placeholder_step_images(output_dir)
    package_path = create_package(output_dir)

    latest = read_status(job_id)
    latest["status"] = "completed"
    latest["progress"] = 100
    latest["current_step"] = "Fallback processing completed"
    latest.pop("error", None)
    latest["outputs"] = {
        "model": output_model.name,
        "log": processing_log_path.name,
        "package": package_path.name,
    }
    write_status(job_id, latest)


def _write_failure_log(
    job_id: str,
    status: dict[str, Any],
    error: Exception,
) -> None:
    """
    Preserve an existing processing log and add failure information to it.
    """
    output_dir = job_dir(job_id) / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    processing_log_path = output_dir / "processing_log.json"
    processing_log: dict[str, Any] = {}

    if processing_log_path.exists():
        try:
            with processing_log_path.open("r", encoding="utf-8") as file:
                existing = json.load(file)

            if isinstance(existing, dict):
                processing_log.update(existing)
        except (OSError, json.JSONDecodeError):
            pass

    processing_log.update(
        {
            "job_id": job_id,
            "status": "failed",
            "gender": status.get("gender"),
            "body_mass_kg": status.get("body_mass_kg"),
            "error_type": type(error).__name__,
            "error": str(error),
            "failed_at": utc_now_iso(),
        }
    )

    with processing_log_path.open("w", encoding="utf-8") as file:
        json.dump(
            processing_log,
            file,
            indent=2,
            ensure_ascii=False,
        )




def run_picture_gpu_pipeline(
    job_id: str,
    status: dict[str, Any],
    progress_range: tuple[int, int] = (7, 14),
) -> dict[str, Any]:
    """
    Ask the picture service (picture/service.py) to run:

        image -> SAM3D -> MHR -> SMPL

    The service writes:
        inputs/input_smpl.npz
        outputs/step_previews/02_sam3d_reconstruction.png
    """

    service = picture_service_state()

    if service.get("state") != "ready":
        raise RuntimeError(
            str(service.get("message") or "Picture service is not ready.")
        )

    gender = str(status.get("gender", "")).lower().strip()

    if gender not in {"female", "male"}:
        raise ValueError(
            "Picture processing requires female or male gender."
        )

    on_gpu = service.get("device") == "cuda"

    start, end = progress_range

    add_step(
        job_id,
        status,
        "Sending photo to the picture service",
        start,
    )

    request = {
        "job_id": job_id,
        "gender": gender,
    }

    client = socket.socket(
        socket.AF_UNIX,
        socket.SOCK_STREAM,
    )

    client.settimeout(600 if on_gpu else 3600)

    try:
        client.connect(str(PICTURE_GPU_SOCKET))

        client.sendall(
            (json.dumps(request) + "\n").encode("utf-8")
        )

        # The service sends progress lines ({"event": "step", ...}) while
        # it works, then one final line with "ok". The socket timeout is
        # per recv, so it limits inactivity, not the total time.
        buffer = b""
        response = None

        while response is None:
            chunk = client.recv(65536)

            if not chunk:
                break

            buffer += chunk

            while b"\n" in buffer and response is None:
                line, buffer = buffer.split(b"\n", 1)

                if not line.strip():
                    continue

                message = json.loads(line.decode("utf-8"))

                if message.get("event") == "step":
                    frac = min(max(float(message.get("frac", 0)), 0.0), 1.0)
                    add_step(
                        job_id,
                        status,
                        str(message.get("text", "")),
                        round(start + frac * (end - start)),
                    )
                else:
                    response = message

    finally:
        client.close()

    if response is None:
        raise RuntimeError(
            "Picture service returned an empty response."
        )

    if not response.get("ok"):
        raise RuntimeError(
            "Picture processing failed: "
            + str(response.get("error", "unknown error"))
        )

    result = response.get("result", {})

    add_step(
        job_id,
        status,
        "Copying reconstruction and calibrating to measured height",
        end,
    )

    gpu_result_dir = (
        Path("/gpu_runtime")
        / "jobs"
        / job_id
        / "results"
    )

    input_smpl = (
        job_dir(job_id)
        / "inputs"
        / "input_smpl.npz"
    )

    preview_dir = (
        job_dir(job_id)
        / "outputs"
        / "step_previews"
    )

    picture_output_dir = (
        job_dir(job_id)
        / "outputs"
        / "picture_pipeline"
    )

    preview_dir.mkdir(parents=True, exist_ok=True)
    picture_output_dir.mkdir(parents=True, exist_ok=True)

    gpu_smpl = gpu_result_dir / "input_smpl.npz"
    gpu_preview = gpu_result_dir / "02_sam3d_reconstruction.png"
    gpu_mesh = gpu_result_dir / "sam3d_fitted_smpl.obj"
    gpu_metrics = gpu_result_dir / "mhr_smpl_fitting_metrics.json"

    if not gpu_smpl.exists():
        raise RuntimeError(
            "Picture service completed but generated SMPL was not found."
        )

    shutil.copy2(gpu_smpl, input_smpl)

    if gpu_preview.exists():
        shutil.copy2(
            gpu_preview,
            preview_dir / "02_sam3d_reconstruction.png",
        )

    if gpu_mesh.exists():
        shutil.copy2(
            gpu_mesh,
            picture_output_dir / "sam3d_fitted_smpl.obj",
        )

    if not gpu_metrics.exists():
        raise RuntimeError(
            "Picture service completed but MHR fitting metrics were not found."
        )

    shutil.copy2(
        gpu_metrics,
        picture_output_dir / "mhr_smpl_fitting_metrics.json",
    )

    # Height calibration
    with gpu_metrics.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    # Everything is in the job folder now; the copies in gpu_runtime hold
    # participant data and must not outlive the job's retention period.
    shutil.rmtree(gpu_result_dir.parent, ignore_errors=True)

    try:
        canonical_height_m = float(
            metrics["canonical_height_m"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            "MHR metrics do not contain a valid canonical_height_m."
        ) from error

    try:
        requested_height_m = float(
            status.get("height_m")
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Missing or invalid height_m in job status."
        ) from error

    if not 1.20 <= requested_height_m <= 2.30:
        raise ValueError(
            "Height must be between 1.20 and 2.30 m."
        )

    if not 0.5 <= canonical_height_m <= 3.0:
        raise RuntimeError(
            f"Implausible canonical SMPL height: "
            f"{canonical_height_m:.6f} m"
        )

    height_scale_factor = (
        requested_height_m / canonical_height_m
    )

    latest = read_status(job_id)

    latest["canonical_smpl_height_m"] = canonical_height_m
    latest["requested_height_m"] = requested_height_m
    latest["height_scale_factor"] = height_scale_factor

    latest["picture_gpu_processing"] = True
    latest["picture_device"] = "cuda" if on_gpu else "cpu"
    latest["sam3d_preview"] = (
        "step_previews/02_sam3d_reconstruction.png"
    )

    write_status(job_id, latest)

    status.clear()
    status.update(latest)

    return result



def normalize_uploaded_smpl(
    job_id: str,
    status: dict[str, Any],
) -> Path:
    """
    Convert uploaded NPZ files server-side before
    scientific processing.
    """

    input_dir = job_dir(job_id) / "inputs"

    if (input_dir / "input_smpl.npz").exists():
        add_step(
            job_id,
            status,
            "Converting NPZ to HIT-compatible PKL",
            8,
        )

    pkl_path, source_format, converted = (
        ensure_hit_pkl(input_dir)
    )

    latest = read_status(job_id)

    latest["smpl_input_format"] = source_format
    latest["smpl_conversion_performed"] = converted

    write_status(job_id, latest)

    status.clear()
    status.update(latest)

    return pkl_path


def run_direct_opensim_job(
    job_id: str,
    status: dict,
    body_mass_kg: float,
) -> None:
    """Scale the generic OpenSim model directly to SMPL surface markers."""
    from processor.direct_opensim_pipeline import scale_smpl_to_opensim

    base = job_dir(job_id)
    input_dir = base / "inputs"
    output_dir = base / "outputs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    npz_path = input_dir / "input_smpl.npz"
    pkl_path = input_dir / "input_smpl.pkl"

    if npz_path.exists():
        smpl_path = npz_path
    elif pkl_path.exists():
        smpl_path = pkl_path
    else:
        raise FileNotFoundError(
            "Direct OpenSim pipeline could not find "
            "input_smpl.npz or input_smpl.pkl"
        )

    # The direct stage reports 48-72 internally; SIPP follows from 15, so
    # squeeze this stage into 9-14 to keep the progress bar moving.
    def stage(progress: float) -> int:
        return round(9 + (progress - 48) * (14 - 9) / (72 - 48))

    add_step(
        job_id,
        status,
        "Loading SMPL body surface",
        stage(48),
    )

    # Picture input: the reconstruction has no absolute scale, so the body
    # surface is scaled to the measured height first (see
    # run_picture_gpu_pipeline). The scaled copy goes to the work folder; the
    # input file stays as reconstructed.
    height_scale_factor = status.get("height_scale_factor")

    if height_scale_factor is not None and smpl_path.suffix == ".npz":
        import numpy as np

        factor = float(height_scale_factor)

        add_step(
            job_id,
            status,
            f"Scaling body surface to measured height (x{factor:.3f})",
            stage(50),
        )

        if not 0.5 <= factor <= 2.0:
            raise ValueError(
                f"Implausible height scale factor: {factor:.4f}"
            )

        with np.load(smpl_path, allow_pickle=True) as data:
            arrays = {key: data[key] for key in data.files}

        if "vertices" not in arrays:
            raise ValueError(
                "Picture SMPL output does not contain 'vertices'."
            )

        arrays["vertices"] = np.asarray(arrays["vertices"]) * factor

        work_dir = base / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        smpl_path = work_dir / "input_smpl_height_scaled.npz"
        np.savez_compressed(smpl_path, **arrays)

        print(
            f"Scaled picture SMPL surface by {factor:.4f} "
            "to the measured height."
        )


    scale_smpl_to_opensim(
        smpl_path=smpl_path,
        subject_mass=float(body_mass_kg),
        output_dir=output_dir,
        gender=str(status.get("gender", "")).lower(),
        on_step=lambda text, progress: add_step(
            job_id, status, text, stage(progress)
        ),
    )

    # The scaled generic model is the input model for SIPP, which then
    # writes the personalised BSIPs into it (personalized_model.osim).
    scaled_model = output_dir / "scaled_generic_model.osim"
    shutil.move(output_dir / "personalized_model.osim", scaled_model)
    shutil.copy2(scaled_model, input_dir / "input_model.osim")

    status["direct_opensim"] = True
    add_step(
        job_id,
        status,
        "Generic OpenSim model scaled to the body surface; running SIPP on it",
        14,
    )


def run_sipp(job_id: str, status: dict, tissue_model: str) -> None:
    """Run the SIPP pipeline on inputs/input_smpl.* and inputs/input_model.osim."""
    gender, body_mass_kg = validate_subject_inputs(status)

    run_sipp_web_pipeline(
        job_id=job_id,
        status=status,
        gender=gender,
        mass=body_mass_kg,
        read_status=read_status,
        write_status=write_status,
        add_step=add_step,
        create_package=create_package,
        create_placeholder_step_images=create_placeholder_step_images,
        tissue_model=tissue_model,
    )


def require_npz_for_surface_models(job_id: str, tissue_model: str) -> None:
    """SOMA and no-tissue SIPP need the full fitted geometry (.npz)."""
    input_dir = job_dir(job_id) / "inputs"

    if (
        tissue_model in {"soma", "smpl"}
        and not (input_dir / "input_smpl.npz").exists()
        and (input_dir / "input_smpl.pkl").exists()
    ):
        raise ValueError(
            "SIPP – SOMA and SIPP – No Internal Tissue "
            "Estimation require an SMPL .npz file containing "
            "the complete fitted geometry. This uploaded .pkl "
            "contains SMPL parameters only and does not preserve "
            "the complete pose needed to reconstruct the same "
            "body surface. Please upload the corresponding .npz "
            "file, or select SIPP – HIT."
        )


def _run_job(job_id: str) -> None:
    """
    Process one job (called by run_job).

    Behavior:
    - SMPL_OPENSIM uses the real SIPP pipeline when REAL_SIPP_ENABLED=true.
    - Other modes use the explicitly marked fallback processor.
    - Gender and body mass are read from status.json.
    - Any exception updates both status.json and processing_log.json.
    """
    status = read_status(job_id)

    try:
        status.pop("error", None)
        write_status(job_id, status)
        add_step(job_id, status, "Worker started", 5)

        mode = str(status.get("mode", "")).strip().upper()
        tissue_model = str(
            status.get("tissue_model", "soma")
        ).strip().lower()
        real_enabled = env_flag("REAL_SIPP_ENABLED", default=False)

        if mode == "SMPL_DIRECT_OPENSIM":
            gender, body_mass_kg = validate_subject_inputs(
                status
            )
            require_npz_for_surface_models(job_id, tissue_model)

            # SMPL -> surface markers -> scaled generic OpenSim model
            run_direct_opensim_job(
                job_id=job_id,
                status=status,
                body_mass_kg=body_mass_kg,
            )

            # Scaled model -> SIPP BSIPs
            normalize_uploaded_smpl(job_id, status)
            run_sipp(job_id, status, tissue_model)

        elif mode == "PICTURE_DIRECT_OPENSIM":
            gender, body_mass_kg = validate_subject_inputs(
                status
            )

            # Picture -> SAM3D -> SMPL
            run_picture_gpu_pipeline(
                job_id,
                status,
                progress_range=(6, 9),
            )

            # SMPL -> surface markers -> scaled generic OpenSim model
            run_direct_opensim_job(
                job_id=job_id,
                status=status,
                body_mass_kg=body_mass_kg,
            )

            # Scaled model -> SIPP BSIPs
            normalize_uploaded_smpl(job_id, status)
            run_sipp(job_id, status, tissue_model)

        elif mode == "PICTURE_OPENSIM" and real_enabled:
            gender, body_mass_kg = validate_subject_inputs(status)

            run_picture_gpu_pipeline(
                job_id,
                status,
            )

            normalize_uploaded_smpl(
                job_id,
                status,
            )

            run_sipp(job_id, status, tissue_model)

        elif mode in {"SMPL_OPENSIM", "SMPL_ONLY"}:
            normalize_uploaded_smpl(job_id, status)

            tissue_model = str(
                status.get("tissue_model", "soma")
            ).strip().lower()

            if mode == "SMPL_OPENSIM":
                require_npz_for_surface_models(job_id, tissue_model)

            if mode == "SMPL_OPENSIM" and real_enabled:
                run_sipp(job_id, status, tissue_model)
            else:
                run_mock_fallback(job_id, status)

        else:
            run_mock_fallback(job_id, status)

    except Exception as error:
        try:
            latest = read_status(job_id)
        except Exception:
            latest = status

        latest["status"] = "failed"
        latest["progress"] = 100
        latest["current_step"] = "Processing failed"
        latest["error"] = str(error)
        latest["error_type"] = type(error).__name__
        write_status(job_id, latest)

        _write_failure_log(job_id, latest, error)

        # Re-raise so RQ records the failed job and traceback.
        raise


def _restore_job_ownership(job_id: str) -> None:
    """
    Give the job folder back to the account that created it.

    The backend creates the job folder as an unprivileged user, while the
    worker runs as root. Without this, folders the worker created stay
    root-owned and the backend's "delete job" cannot remove them.
    """
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return

    root = job_dir(job_id)

    try:
        owner = root.stat()
    except FileNotFoundError:
        return

    uid, gid = owner.st_uid, owner.st_gid

    if uid == 0:
        return

    failures = 0

    for current, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            try:
                os.chown(
                    os.path.join(current, name),
                    uid,
                    gid,
                    follow_symlinks=False,
                )
            except OSError:
                failures += 1

    if failures:
        print(
            f"Job {job_id}: could not change owner of "
            f"{failures} path(s)",
            flush=True,
        )


def run_job(job_id: str) -> None:
    """Main RQ worker entry point."""
    try:
        _run_job(job_id)
    finally:
        _restore_job_ownership(job_id)
