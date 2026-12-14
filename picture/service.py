"""Picture service: front image -> SAM 3D Body -> MHR -> SMPL.

Runs in its own container (see Dockerfile and docker-compose.yml) and serves
the worker over a Unix socket in the shared gpu_runtime folder:

    request:  {"job_id": "...", "gender": "female" | "male"}\n
    response: {"ok": true, "result": {...}}\n  or  {"ok": false, "error": "..."}\n

It reads the uploaded image from the job folder and writes its results to
gpu_runtime/jobs/<job_id>/results/, from where the worker copies them.

The service uses the GPU when one is visible and the CPU otherwise. Its state
is published in gpu_runtime/picture_service.json, which the backend reads to
tell the web page whether the Picture modes can be used, and how fast they are.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

JOBS_ROOT = Path(os.environ.get("JOBS_DIR", "/data/jobs"))
RUNTIME_DIR = Path(os.environ.get("GPU_RUNTIME_DIR", "/gpu_runtime"))
SOCKET_PATH = RUNTIME_DIR / "picture_gpu.sock"
STATUS_PATH = RUNTIME_DIR / "picture_service.json"

CHECKPOINT_DIR = Path(os.environ.get("SAM3D_CHECKPOINT_DIR", "/checkpoints"))
SAM_CHECKPOINT = CHECKPOINT_DIR / "model.ckpt"
SAM_MHR = CHECKPOINT_DIR / "assets" / "mhr_model.pt"
SAM_CONFIG = CHECKPOINT_DIR / "model_config.yaml"

APP_DIR = Path(__file__).resolve().parent
SAM_EXPORTER = APP_DIR / "export_sam3d_output.py"
MHR_CONVERTER = APP_DIR / "sam3d_npz_to_smpl.py"

HEARTBEAT_SECONDS = 30
STALE_RESULT_SECONDS = 24 * 3600

_state_lock = threading.Lock()
_state: dict = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def publish(**changes) -> None:
    """Update and atomically write the status file read by the backend."""
    with _state_lock:
        _state.update(changes)
        _state["heartbeat"] = utc_now()
        tmp = STATUS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_state, indent=2))
        os.chmod(tmp, 0o644)
        tmp.replace(STATUS_PATH)


def heartbeat() -> None:
    while True:
        time.sleep(HEARTBEAT_SECONDS)
        try:
            publish()
        except OSError:
            traceback.print_exc()


def detect_device() -> dict:
    import torch

    if torch.cuda.is_available():
        return {"device": "cuda", "gpu_name": torch.cuda.get_device_name(0)}
    return {"device": "cpu", "gpu_name": None}


def missing_checkpoint_files() -> list[str]:
    return [
        str(path.relative_to(CHECKPOINT_DIR))
        for path in (SAM_CHECKPOINT, SAM_MHR, SAM_CONFIG)
        if not path.is_file()
    ]


def prefetch_public_weights() -> None:
    """Download the human detector and depth model once, into the cache volume.

    SAM 3D Body loads both by URL / Hugging Face name; they are public. Doing
    it at start-up keeps the first job from spending minutes on downloads.
    """
    sys.path.insert(0, os.environ.get("SAM3D_ROOT", "/opt/sam-3d-body"))

    from detectron2.utils.file_io import PathManager
    from moge.model.v2 import MoGeModel

    vitdet_url = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
        "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    )
    print("Prefetching ViTDet detector weights...", flush=True)
    PathManager.get_local_path(vitdet_url)

    print("Prefetching MoGe-2 depth model...", flush=True)
    MoGeModel.from_pretrained("microsoft/moge-2-vitl-normal")


def remove_stale_results() -> None:
    """Results are normally removed by the worker; this catches leftovers."""
    jobs_dir = RUNTIME_DIR / "jobs"
    if not jobs_dir.is_dir():
        return
    cutoff = time.time() - STALE_RESULT_SECONDS
    for path in jobs_dir.iterdir():
        try:
            if path.is_dir() and path.stat().st_mtime < cutoff:
                shutil.rmtree(path)
                print("Removed stale result folder:", path, flush=True)
        except OSError:
            traceback.print_exc()


STEP_PREFIX = "SIPP_STEP|"


def run(command: list, emit=None, cwd: Path | None = None) -> None:
    """Run a script, echo its output to the log, and forward its
    'SIPP_STEP|<fraction>|<text>' lines to emit(text, fraction)."""
    print("\nRUN:", " ".join(map(str, command)), flush=True)
    args = [str(x) for x in command]
    with subprocess.Popen(
        args,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if emit is not None and line.startswith(STEP_PREFIX):
                try:
                    _, frac, text = line.rstrip("\n").split("|", 2)
                    emit(text, float(frac))
                except (ValueError, OSError):
                    traceback.print_exc()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args)


def find_input_image(input_dir: Path) -> Path:
    matches = [
        input_dir / f"input_image{ext}"
        for ext in (".jpg", ".jpeg", ".png")
        if (input_dir / f"input_image{ext}").exists()
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one input image; found {matches}")
    return matches[0]


def process_job(job_id: str, gender: str, emit=None) -> dict:
    if not job_id or "/" in job_id or ".." in job_id:
        raise ValueError("Invalid job_id")

    gender = str(gender).lower().strip()
    if gender not in {"female", "male"}:
        raise ValueError("gender must be female or male")

    if _state.get("state") != "ready":
        raise RuntimeError(_state.get("message", "Picture service is not ready."))

    image_path = find_input_image(JOBS_ROOT / job_id / "inputs")

    gpu_job_dir = RUNTIME_DIR / "jobs" / job_id
    if gpu_job_dir.exists():
        shutil.rmtree(gpu_job_dir)
    work_dir = gpu_job_dir / "work"
    result_dir = gpu_job_dir / "results"
    work_dir.mkdir(parents=True)
    result_dir.mkdir(parents=True)

    sam_output = work_dir / "sam3d_output.npz"
    sam_preview = result_dir / "02_sam3d_reconstruction.png"
    fitted_smpl = result_dir / "input_smpl.npz"
    fitted_mesh = result_dir / "sam3d_fitted_smpl.obj"
    fitting_metrics = result_dir / "mhr_smpl_fitting_metrics.json"

    try:
        run([
            sys.executable, SAM_EXPORTER,
            "--image", image_path,
            "--checkpoint", SAM_CHECKPOINT,
            "--mhr", SAM_MHR,
            "--output", sam_output,
            "--preview", sam_preview,
        ], emit)

        run([
            sys.executable, MHR_CONVERTER,
            "--input", sam_output,
            "--output", fitted_smpl,
            "--gender", gender,
            "--mesh", fitted_mesh,
            "--metrics", fitting_metrics,
        ], emit)
    except BaseException:
        # Nothing will be collected: remove the participant data now.
        shutil.rmtree(gpu_job_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if not fitted_smpl.exists():
        raise RuntimeError("MHR conversion did not create input_smpl.npz")
    if not sam_preview.exists():
        raise RuntimeError("SAM3D preview was not created")

    return {
        "job_id": job_id,
        "status": "completed",
        "device": _state.get("device"),
        "input_smpl": str(fitted_smpl),
        "sam3d_preview": str(sam_preview),
        "smpl_mesh": str(fitted_mesh),
        "metrics": str(fitting_metrics),
    }


def handle_connection(conn: socket.socket) -> None:
    with conn:
        raw = b""
        while not raw.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            raw += chunk

        try:
            request = json.loads(raw.decode("utf-8"))
            if request.get("action") == "status":
                response = {"ok": True, "result": dict(_state)}
            else:
                publish(busy_job=request.get("job_id"))
                try:
                    def emit(text: str, frac: float) -> None:
                        # Progress line for the worker's job timeline.
                        conn.sendall((json.dumps(
                            {"event": "step", "text": text, "frac": frac}
                        ) + "\n").encode("utf-8"))

                    result = process_job(request["job_id"], request["gender"], emit)
                finally:
                    publish(busy_job=None)
                response = {"ok": True, "result": result}
        except subprocess.CalledProcessError as exc:
            traceback.print_exc()
            response = {
                "ok": False,
                "error": f"{Path(str(exc.cmd[1])).name} failed (exit code {exc.returncode}); "
                         "see 'docker compose logs picture'",
                "error_type": type(exc).__name__,
            }
        except Exception as exc:
            traceback.print_exc()
            response = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}

        conn.sendall((json.dumps(response) + "\n").encode("utf-8"))


def prepare() -> None:
    """Check the checkpoint and fetch public weights; sets the published state."""
    if _state.get("device") != "cuda":
        # SAM 3D Body moves its inputs to CUDA unconditionally.
        publish(
            state="no_gpu",
            message="Picture modes need an NVIDIA GPU, and none is available to this service.",
        )
        return

    missing = missing_checkpoint_files()
    if missing:
        publish(
            state="missing_checkpoint",
            message=(
                "Picture modes are not set up on this server: the SAM 3D Body "
                "checkpoint is missing (see docs/SETUP.md)."
            ),
            missing=missing,
        )
        print(
            f"SAM 3D Body checkpoint incomplete in {CHECKPOINT_DIR}; missing: {missing}. "
            "Download facebook/sam-3d-body-dinov3 into assets/sam-3d-body-dinov3/ "
            "and restart this service.",
            flush=True,
        )
        return

    publish(state="downloading", message="Downloading detector and depth-model weights.")
    try:
        prefetch_public_weights()
    except Exception as exc:
        traceback.print_exc()
        publish(
            state="error",
            message=f"Could not download the detector / depth-model weights: {exc}",
        )
        return

    publish(state="ready", message="Picture service ready.")


def main() -> None:
    # 'docker compose stop' sends SIGTERM: leave through the finally block so
    # the socket is removed and the stopped state is published.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    remove_stale_results()

    publish(
        state="starting",
        message="Picture service is starting.",
        started=utc_now(),
        busy_job=None,
        **detect_device(),
    )
    print(f"Device: {_state['device']} {_state['gpu_name'] or ''}", flush=True)
    if _state["device"] == "cpu":
        print("No GPU visible: the Picture modes need an NVIDIA GPU and stay off.", flush=True)

    threading.Thread(target=heartbeat, daemon=True).start()

    if SOCKET_PATH.exists() or SOCKET_PATH.is_symlink():
        SOCKET_PATH.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(SOCKET_PATH))
    os.chmod(SOCKET_PATH, 0o666)
    server.listen(4)
    print(f"Picture service listening: {SOCKET_PATH}", flush=True)

    threading.Thread(target=prepare, daemon=True).start()

    try:
        while True:
            conn, _ = server.accept()
            handle_connection(conn)
    finally:
        server.close()
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()
        publish(state="stopped", message="Picture service stopped.")


if __name__ == "__main__":
    main()
