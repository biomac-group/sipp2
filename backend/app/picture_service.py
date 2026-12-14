"""Read the picture service's published state (see picture/service.py)."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GPU_RUNTIME_DIR = Path(os.getenv("GPU_RUNTIME_DIR", "/gpu_runtime"))
SOCKET_PATH = GPU_RUNTIME_DIR / "picture_gpu.sock"
STATUS_PATH = GPU_RUNTIME_DIR / "picture_service.json"

# The service rewrites its status file every 30 s.
STALE_SECONDS = 120

NOT_INSTALLED = {
    "state": "not_installed",
    "message": (
        "Picture modes are not set up on this server "
        "(the picture service is not running)."
    ),
}


def picture_service_state() -> dict[str, Any]:
    if not SOCKET_PATH.exists():
        return dict(NOT_INSTALLED)

    try:
        state = json.loads(STATUS_PATH.read_text())
        heartbeat = datetime.fromisoformat(state["heartbeat"])
    except (OSError, ValueError, KeyError, TypeError):
        return dict(NOT_INSTALLED)

    if (datetime.now(timezone.utc) - heartbeat).total_seconds() > STALE_SECONDS:
        return dict(NOT_INSTALLED)

    return state


def picture_capabilities() -> dict[str, Any]:
    """The part of the state the web page needs."""
    state = picture_service_state()
    return {
        "available": state.get("state") == "ready",
        "state": state.get("state"),
        "device": state.get("device"),
        "message": state.get("message"),
    }
