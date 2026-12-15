import json
import secrets
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from redis import Redis
from rq import Queue
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from .config import settings
from .picture_service import picture_capabilities
from .security import (
    assert_job_token,
    assert_total_upload_size,
    ensure_extension,
    save_upload,

)
from .storage import job_dir, public_status, read_status, write_status


app = FastAPI(title="SIPP Public Backend", version="0.1.0")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return PlainTextResponse(
        "Rate limit exceeded. Please try again later.",
        status_code=429,
    )


allowed_origins = [
    origin.strip()
    for origin in settings.allowed_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins
    or ["http://localhost:8080", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def enqueue_job(job_id: str) -> None:
    """
    Queue the job for the background worker.

    FastAPI only saves files and queues the job. Uploaded PKL files and the
    scientific pipeline are handled inside the isolated worker process.
    """
    redis = Redis.from_url(settings.redis_url)
    queue = Queue(settings.queue_name, connection=redis)

    queue.enqueue(
        "processor.run_job",
        job_id,
        job_timeout=settings.job_timeout_seconds,
    )


def delete_job_folder(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def read_json_if_available(path: Path) -> dict[str, Any] | None:
    """Read a generated JSON file without exposing filesystem paths."""
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    return data if isinstance(data, dict) else None


def numeric_value(value: Any) -> float | None:
    """Convert JSON/status values to finite floats when possible."""
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if result != result or result in {float("inf"), float("-inf")}:
        return None

    return result


def build_validation_summary(
    current_job_id: str,
    status: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Build a public, job-local validation summary for the completed-job UI.

    This contains only standalone checks from the current web job. It does not
    include private benchmark comparisons against the offline reference data.
    """
    output_dir = job_dir(current_job_id) / "outputs"
    bsip = read_json_if_available(output_dir / "bsip_validation.json")
    opensim = read_json_if_available(output_dir / "opensim_validation.json")

    if bsip is None and opensim is None:
        return None

    bsip = bsip or {}
    opensim = opensim or {}

    requested_mass = numeric_value(status.get("body_mass_kg"))
    generated_mass = numeric_value(opensim.get("total_model_mass_kg"))

    mass_difference = None
    mass_difference_percent = None
    if requested_mass is not None and generated_mass is not None:
        mass_difference = generated_mass - requested_mass
        if requested_mass != 0:
            mass_difference_percent = mass_difference / requested_mass * 100

    valid_segments = list(bsip.get("valid_segments") or [])
    fallback_segments = list(bsip.get("fallback_segments") or [])
    invalid_segments = list(bsip.get("invalid_segments") or [])
    bsip_defaults = list(bsip.get("model_default_segments") or [])
    opensim_defaults = list(opensim.get("model_default_segments") or [])
    model_default_segments = sorted(set(bsip_defaults + opensim_defaults))
    invalid_bodies = list(opensim.get("invalid_bodies") or [])
    nonpositive_inertia_bodies = list(
        opensim.get("nonpositive_principal_inertia_bodies") or []
    )

    invalid_segment_names = [
        item.get("segment")
        if isinstance(item, dict)
        else item
        for item in invalid_segments
    ]
    invalid_segment_names = [
        item
        for item in invalid_segment_names
        if item
    ]

    total_segments = len(
        set(
            valid_segments
            + fallback_segments
            + invalid_segment_names
            + model_default_segments
        )
    )

    warnings: list[str] = []

    if bsip and not bool(bsip.get("passed")):
        warnings.append("One or more BSIP validation checks did not pass.")

    if opensim and not bool(opensim.get("passed")):
        warnings.append("One or more OpenSim validation checks did not pass.")

    if fallback_segments:
        warnings.append(
            f"{len(fallback_segments)} segment(s) used fallback values."
        )

    if invalid_segments:
        warnings.append(
            f"{len(invalid_segments)} BSIP segment(s) were marked invalid."
        )

    if model_default_segments:
        warnings.append(
            f"{len(model_default_segments)} segment(s) retained model-default values."
        )

    if invalid_bodies:
        warnings.append(
            f"{len(invalid_bodies)} OpenSim body/bodies were marked invalid."
        )

    if nonpositive_inertia_bodies:
        warnings.append(
            "Non-positive principal inertia was detected for: "
            + ", ".join(nonpositive_inertia_bodies)
        )

    if bsip and bsip.get("mass_valid") is False:
        warnings.append("The raw BSIP total mass was outside its tolerance.")

    if opensim and opensim.get("mass_valid") is False:
        warnings.append("The generated OpenSim model mass was outside tolerance.")

    return {
        "requested_body_mass_kg": requested_mass,
        "generated_body_mass_kg": generated_mass,
        "mass_difference_kg": mass_difference,
        "mass_difference_percent": mass_difference_percent,
        "mass_valid": opensim.get("mass_valid"),
        "bsip_passed": bsip.get("passed"),
        "opensim_passed": opensim.get("passed"),
        "valid_segments": len(valid_segments),
        "total_segments": total_segments,
        "fallback_segments": fallback_segments,
        "invalid_segments": invalid_segments,
        "model_default_segments": model_default_segments,
        "opensim_invalid_bodies": invalid_bodies,
        "nonpositive_principal_inertia_bodies": nonpositive_inertia_bodies,
        "warnings": warnings,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "sipp-backend",
        "version": "0.1.0",
    }


@app.get("/api/capabilities")
def capabilities():
    """What this server can run; the page disables what is not available."""
    return {"picture": picture_capabilities()}


@app.post("/api/jobs")
@limiter.limit("5/minute")
async def create_job(
    request: Request,
    mode: str = Form(...),
    gender: str = Form(...),
    body_mass_kg: float = Form(...),
    height_m: float | None = Form(None),
    tissue_model: str = Form("hit"),

    smpl_file: UploadFile | None = File(None),
    osim_file: UploadFile | None = File(None),
    image_file: UploadFile | None = File(None),
):
    mode = mode.upper().strip()
    gender = gender.lower().strip()
    tissue_model = tissue_model.lower().strip()

    if tissue_model not in {"soma", "hit", "smpl"}:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid tissue model. Expected SOMA, HIT, "
                "or no internal tissue estimation."
            ),
        )

    if mode not in {
        "SMPL_OPENSIM",
        "SMPL_ONLY",
        "PICTURE_OPENSIM",
        "SMPL_DIRECT_OPENSIM",
        "PICTURE_DIRECT_OPENSIM",
    }:
        raise HTTPException(
            status_code=400,
            detail="Invalid processing mode.",
        )

    if gender not in {"female", "male"}:
        raise HTTPException(
            status_code=400,
            detail="Gender must be either female or male.",
        )

    if not 20 <= body_mass_kg <= 300:
        raise HTTPException(
            status_code=400,
            detail="Body mass must be between 20 and 300 kg.",
        )

    if mode in {"PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"}:
        picture = picture_capabilities()
        if not picture["available"]:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Picture modes are not available on this server right now. "
                    + (picture["message"] or "")
                ).strip(),
            )

        if height_m is None or not 1.20 <= height_m <= 2.30:
            raise HTTPException(
                status_code=400,
                detail="Height must be between 1.20 and 2.30 m for picture processing.",
            )

    if mode == "SMPL_OPENSIM":
        ensure_extension(smpl_file, {".pkl", ".npz"}, "SMPL file")
        ensure_extension(osim_file, {".osim"}, "OpenSim model")

    elif mode == "SMPL_DIRECT_OPENSIM":
        ensure_extension(smpl_file, {".pkl", ".npz"}, "SMPL file")

    elif mode == "SMPL_ONLY":
        ensure_extension(smpl_file, {".pkl", ".npz"}, "SMPL file")

    elif mode == "PICTURE_OPENSIM":
        ensure_extension(
            image_file,
            {".jpg", ".jpeg", ".png"},
            "Image file",
        )
        ensure_extension(osim_file, {".osim"}, "OpenSim model")

    elif mode == "PICTURE_DIRECT_OPENSIM":
        ensure_extension(
            image_file,
            {".jpg", ".jpeg", ".png"},
            "Image file",
        )

    job_id = str(uuid.uuid4())
    access_token = secrets.token_urlsafe(32)

    current_job_dir = job_dir(job_id)
    input_dir = current_job_dir / "inputs"
    output_dir = current_job_dir / "outputs"

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_sizes: list[int] = []
    input_files: dict[str, str] = {}

    if smpl_file:
        smpl_suffix = Path(
            smpl_file.filename or ""
        ).suffix.lower()

        target = input_dir / f"input_smpl{smpl_suffix}"

        saved_sizes.append(
            await save_upload(
                smpl_file,
                target,
                "SMPL file",
            )
        )

        input_files["smpl"] = str(target)
        input_files["smpl_format"] = smpl_suffix.lstrip(".")

    if osim_file:
        target = input_dir / "input_model.osim"
        saved_sizes.append(
            await save_upload(osim_file, target, "OpenSim model")
        )
        input_files["osim"] = str(target)

    if image_file:
        ext = Path(image_file.filename or "").suffix.lower()
        target = input_dir / f"input_image{ext}"
        saved_sizes.append(
            await save_upload(image_file, target, "Image file")
        )
        input_files["image"] = str(target)

    assert_total_upload_size(saved_sizes)

    now = utc_now_iso()

    status = {
        "job_id": job_id,
        "access_token": access_token,
        "mode": mode,
        "gender": gender,
        "tissue_model": tissue_model,
        "body_mass_kg": body_mass_kg,
        "height_m": height_m,
        "status": "queued",
        "progress": 0,
        "current_step": "Job queued",
        "steps": [],
        "created_at": now,
        "updated_at": now,

        "input_files": input_files,
        "outputs": {},
        "error": None,
    }

    write_status(job_id, status)
    enqueue_job(job_id)

    return {
        "job_id": job_id,
        "access_token": access_token,
        "status": "queued",
        "status_url": f"/api/jobs/{job_id}?token={access_token}",
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, token: str):
    status = read_status(job_id)
    assert_job_token(status, token)

    response = public_status(status)
    response["gender"] = status.get("gender")
    response["body_mass_kg"] = status.get("body_mass_kg")
    response["height_m"] = status.get("height_m")
    response["tissue_model"] = status.get("tissue_model")
    response["height_scale_factor"] = status.get("height_scale_factor")
    response["validation_summary"] = build_validation_summary(job_id, status)

    sam3d_preview = (
        job_dir(job_id)
        / "outputs"
        / "step_previews"
        / "02_sam3d_reconstruction.png"
    )
    response["sam3d_preview_available"] = sam3d_preview.exists()

    return response


@app.get("/api/jobs/{job_id}/logs")
def get_job_logs(job_id: str, token: str):
    status = read_status(job_id)
    assert_job_token(status, token)

    log_path = job_dir(job_id) / "outputs" / "processing_log.json"

    if not log_path.exists():
        return PlainTextResponse(
            content=(
                f"Job status: {status.get('status')}\n"
                f"Current step: {status.get('current_step')}"
            ),
            status_code=200,
        )

    return FileResponse(
        path=log_path,
        media_type="application/json",
        filename="processing_log.json",
    )



@app.get("/api/jobs/{job_id}/preview/sam3d")
def get_sam3d_preview(job_id: str, token: str):
    status = read_status(job_id)
    assert_job_token(status, token)

    preview_path = (
        job_dir(job_id)
        / "outputs"
        / "step_previews"
        / "02_sam3d_reconstruction.png"
    )

    if not preview_path.exists():
        raise HTTPException(
            status_code=404,
            detail="SAM3D reconstruction preview is not available yet.",
        )

    return FileResponse(
        path=preview_path,
        media_type="image/png",
    )


@app.get("/api/jobs/{job_id}/download/{kind}")
def download_output(
    job_id: str,
    kind: str,
    token: str,
    background_tasks: BackgroundTasks,
):
    status = read_status(job_id)
    assert_job_token(status, token)

    if status.get("status") != "completed":
        raise HTTPException(
            status_code=400,
            detail="Job is not completed yet.",
        )

    outputs = {
        "model": ("personalized_model.osim", "personalized_model.osim"),
        "log": ("processing_log.json", "processing_log.json"),
        "package": ("result_package.zip", "result_package.zip"),
        "command_log": (
            "real_sipp_command.log",
            "real_sipp_command.log",
        ),
    }

    if kind not in outputs:
        raise HTTPException(
            status_code=404,
            detail="Unknown download type.",
        )

    filename, download_name = outputs[kind]
    path = job_dir(job_id) / "outputs" / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Requested output file not found.",
        )


    return FileResponse(
        path=path,
        filename=download_name,
    )


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str, token: str):
    status = read_status(job_id)
    assert_job_token(status, token)

    path = job_dir(job_id)

    if path.exists():
        shutil.rmtree(path, ignore_errors=True)

    return {
        "job_id": job_id,
        "status": "deleted",
    }
