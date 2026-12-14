import re
import requests
from pathlib import Path

from fastapi import HTTPException, UploadFile, Request

from .config import settings


def mb_to_bytes(value_mb: int) -> int:
    return value_mb * 1024 * 1024


def safe_filename(name: str | None, fallback: str) -> str:
    if not name:
        return fallback

    name = Path(name).name
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)

    if not name:
        return fallback

    return name


def ensure_extension(upload: UploadFile | None, allowed: set[str], label: str) -> None:
    if upload is None:
        raise HTTPException(status_code=400, detail=f"{label} is required.")

    suffix = Path(upload.filename or "").suffix.lower()

    if suffix not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise HTTPException(
            status_code=400,
            detail=f"{label} must be one of: {allowed_text}",
        )


def upload_limit_for_file(upload: UploadFile, label: str) -> int:
    suffix = Path(upload.filename or "").suffix.lower()

    if suffix in {".pkl", ".npz"}:
        return mb_to_bytes(settings.max_pkl_mb)

    if suffix == ".osim":
        return mb_to_bytes(settings.max_osim_mb)

    if suffix in {".jpg", ".jpeg", ".png"}:
        return mb_to_bytes(settings.max_image_mb)

    raise HTTPException(status_code=400, detail=f"Unsupported file type for {label}.")


async def save_upload(upload: UploadFile, target_path: Path, label: str) -> int:
    max_bytes = upload_limit_for_file(upload, label)

    target_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0

    with open(target_path, "wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break

            total += len(chunk)

            if total > max_bytes:
                target_path.unlink(missing_ok=True)
                limit_mb = max_bytes // (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"{label} is too large. Maximum allowed size is {limit_mb} MB.",
                )

            f.write(chunk)

    return total


def assert_total_upload_size(file_sizes: list[int]) -> None:
    total = sum(file_sizes)
    max_total = mb_to_bytes(settings.max_total_upload_mb)

    if total > max_total:
        raise HTTPException(
            status_code=413,
            detail=f"Total upload is too large. Maximum allowed total size is {settings.max_total_upload_mb} MB.",
        )


def assert_job_token(status: dict, token: str | None) -> None:
    if not token or token != status.get("access_token"):
        raise HTTPException(status_code=403, detail="Invalid or missing job access token.")


def get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()

    if request.client:
        return request.client.host

    return "unknown"
