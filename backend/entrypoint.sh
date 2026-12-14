#!/bin/sh
# The job folder is bind-mounted from the host (./jobs_runtime). Docker creates
# it as root if it does not exist, and an existing one belongs to whichever
# host user cloned the repository. Hand it to the backend user, then drop root.
set -eu

if [ "$(id -u)" = "0" ]; then
    mkdir -p "${JOBS_DIR:-/data/jobs}"
    chown appuser:appuser "${JOBS_DIR:-/data/jobs}"
    exec setpriv --reuid=appuser --regid=appuser --init-groups "$@"
fi

exec "$@"
