import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings

JOBS_DIR = Path(settings.jobs_dir)
JOBS_DIR.mkdir(parents=True, exist_ok=True)


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def read_status(job_id: str) -> dict[str, Any]:
    path = status_path(job_id)
    if not path.exists():
        raise FileNotFoundError(job_id)
    return json.loads(path.read_text())


def write_status(job_id: str, data: dict[str, Any]) -> None:
    path = status_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(data, indent=2))


def public_status(data: dict[str, Any]) -> dict[str, Any]:
    # Do not expose token or private paths.
    return {
        "job_id": data["job_id"],
        "mode": data.get("mode"),
        "status": data.get("status"),
        "progress": data.get("progress", 0),
        "current_step": data.get("current_step", ""),
        "steps": data.get("steps", []),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "error": data.get("error"),
        "outputs": data.get("outputs", {}),
    }
