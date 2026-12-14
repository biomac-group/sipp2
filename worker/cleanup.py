import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


JOBS_DIR = Path(
    os.getenv("JOBS_DIR", "/data/jobs")
).resolve()

RETENTION_DAYS = int(
    os.getenv("RETENTION_DAYS", "14")
)

CLEANUP_INTERVAL_SECONDS = int(
    os.getenv("CLEANUP_INTERVAL_SECONDS", "3600")
)

# Job folders whose status.json is gone (a job deleted while files remained,
# e.g. because they were still being written) are removed once nothing in
# them has changed for this long.
ORPHAN_GRACE_SECONDS = int(
    os.getenv("ORPHAN_GRACE_SECONDS", "3600")
)

# Only folders named like job IDs (uuid4) are touched. Other folders in
# JOBS_DIR, such as benchmark results, are left alone.
JOB_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


def parse_timestamp(value: str) -> datetime:
    value = value.strip()

    if value.endswith("Z"):
        value = value[:-1] + "+00:00"

    timestamp = datetime.fromisoformat(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(
            tzinfo=timezone.utc
        )

    return timestamp.astimezone(timezone.utc)


def newest_mtime(path: Path) -> float:
    newest = path.stat().st_mtime

    for current, dirs, files in os.walk(path):
        for name in [*dirs, *files]:
            try:
                newest = max(
                    newest,
                    os.lstat(os.path.join(current, name)).st_mtime,
                )
            except OSError:
                pass

    return newest


def remove_orphaned_job(job_dir: Path) -> None:
    """Remove a job folder without status.json once it has been idle."""
    if not JOB_ID_PATTERN.match(job_dir.name):
        return

    idle_seconds = time.time() - newest_mtime(job_dir)

    if idle_seconds < ORPHAN_GRACE_SECONDS:
        return

    print(
        "Deleting orphaned job folder (no status.json):",
        job_dir.name,
        flush=True,
    )

    shutil.rmtree(
        job_dir,
        ignore_errors=False,
    )


def cleanup_expired_jobs() -> None:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(
        days=RETENTION_DAYS
    )

    if not JOBS_DIR.exists():
        return

    for job_dir in JOBS_DIR.iterdir():
        if not job_dir.is_dir():
            continue

        status_path = (
            job_dir / "status.json"
        )

        if not status_path.exists():
            try:
                remove_orphaned_job(job_dir)
            except Exception as exc:
                print(
                    f"Skipping {job_dir.name}: {exc}",
                    flush=True,
                )
            continue

        try:
            status = json.loads(
                status_path.read_text()
            )

            created_at = status.get(
                "created_at"
            )

            if not created_at:
                continue

            created = parse_timestamp(
                created_at
            )

        except Exception as exc:
            print(
                f"Skipping {job_dir.name}: "
                f"cannot read created_at: {exc}",
                flush=True,
            )
            continue

        if created <= cutoff:
            print(
                "Deleting expired job:",
                job_dir.name,
                "created:",
                created.isoformat(),
                flush=True,
            )

            shutil.rmtree(
                job_dir,
                ignore_errors=False,
            )


def cleanup_loop() -> None:
    print(
        f"Cleanup service started: "
        f"retention={RETENTION_DAYS} days, "
        f"jobs={JOBS_DIR}",
        flush=True,
    )

    while True:
        try:
            cleanup_expired_jobs()
        except Exception as exc:
            print(
                f"Cleanup error: {exc}",
                flush=True,
            )

        time.sleep(
            CLEANUP_INTERVAL_SECONDS
        )


if __name__ == "__main__":
    cleanup_loop()
