#!/usr/bin/env bash
set -Eeuo pipefail

# Native macOS launcher for the SIPP scientific worker.
# The UI/backend/Redis may run in Docker, while HIT, SMPL-Fitting,
# Blender BSIP estimation, and OpenSim run in the native sipp-mac Conda env.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV_NAME="${SIPP_CONDA_ENV:-sipp-mac}"

find_conda_setup() {
  local candidates=(
    "/opt/anaconda3/etc/profile.d/conda.sh"
    "${HOME}/anaconda3/etc/profile.d/conda.sh"
    "${HOME}/miniconda3/etc/profile.d/conda.sh"
    "/opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh"
  )

  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

activate_conda_environment() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${CONDA_ENV_NAME}" ]] \
    && [[ -n "${CONDA_PREFIX:-}" ]] \
    && [[ -x "${CONDA_PREFIX}/bin/python" ]]; then
    return 0
  fi

  local conda_setup
  if ! conda_setup="$(find_conda_setup)"; then
    echo "ERROR: Could not locate conda.sh." >&2
    echo "Activate '${CONDA_ENV_NAME}' manually, then rerun this script." >&2
    exit 1
  fi

  # shellcheck disable=SC1090
  source "${conda_setup}"
  conda activate "${CONDA_ENV_NAME}"
}

activate_conda_environment

PYTHON_BIN="${CONDA_PREFIX}/bin/python"
BLENDER_DEFAULT="/Applications/Blender.app/Contents/MacOS/Blender"

export APP_ENV="${APP_ENV:-development}"

export JOBS_DIR="${JOBS_DIR:-${PROJECT_ROOT}/jobs}"
export REFERENCE_DIR="${REFERENCE_DIR:-${PROJECT_ROOT}/reference}"
export SIPP_REPO_DIR="${SIPP_REPO_DIR:-${REFERENCE_DIR}}"

export HIT_DIR="${HIT_DIR:-${REFERENCE_DIR}/HIT}"
export SKEL_DIR="${SKEL_DIR:-${REFERENCE_DIR}/SKEL}"
export SMPL_FITTING_DIR="${SMPL_FITTING_DIR:-${REFERENCE_DIR}/SMPL-Fitting}"
export SMPLX_MODELS_PATH="${SMPLX_MODELS_PATH:-${SMPL_FITTING_DIR}/data/body_models}"
export REFERENCE_OSIM="${REFERENCE_OSIM:-${REFERENCE_DIR}/data/resources/unscaled_generic.osim}"

export HIT_PYTHON="${HIT_PYTHON:-${PYTHON_BIN}}"
export SMPL_FITTING_PYTHON="${SMPL_FITTING_PYTHON:-${PYTHON_BIN}}"
export OPENSIM_PYTHON="${OPENSIM_PYTHON:-${PYTHON_BIN}}"

export BLENDER_EXECUTABLE="${BLENDER_EXECUTABLE:-${BLENDER_DEFAULT}}"
export BLENDER_SITE_DIR="${BLENDER_SITE_DIR:-${PROJECT_ROOT}/blender_site_mac}"

export SMPL_FITTING_BODY_MODELS_DIR="${SMPL_FITTING_BODY_MODELS_DIR:-${SMPL_FITTING_DIR}/data/body_models}"
export SMPL_FITTING_PRIOR_DIR="${SMPL_FITTING_PRIOR_DIR:-${SMPL_FITTING_DIR}/data/prior}"

export REAL_SIPP_ENABLED="${REAL_SIPP_ENABLED:-true}"
export USE_BLENDER_FOR_BSIP="${USE_BLENDER_FOR_BSIP:-true}"

export HIT_DEVICE="${HIT_DEVICE:-cpu}"
export SKEL_DEVICE="${SKEL_DEVICE:-cpu}"

export REDIS_URL="${REDIS_URL:-redis://localhost:6379/0}"
export QUEUE_NAME="${QUEUE_NAME:-sipp_jobs}"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND="${MPLBACKEND:-Agg}"

LEAP_DIR="${HIT_DIR}/hit/external/leap"

PYTHON_PATH_PARTS=(
  "${PROJECT_ROOT}/worker"
  "${REFERENCE_DIR}"
  "${HIT_DIR}"
  "${SKEL_DIR}"
  "${SMPL_FITTING_DIR}"
)

if [[ -d "${LEAP_DIR}" ]]; then
  PYTHON_PATH_PARTS+=("${LEAP_DIR}")
fi

JOINED_PYTHONPATH="$(IFS=:; echo "${PYTHON_PATH_PARTS[*]}")"

if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${JOINED_PYTHONPATH}:${PYTHONPATH}"
else
  export PYTHONPATH="${JOINED_PYTHONPATH}"
fi

required_paths=(
  "${JOBS_DIR}"
  "${REFERENCE_DIR}"
  "${HIT_DIR}"
  "${SKEL_DIR}"
  "${SMPL_FITTING_DIR}"
  "${REFERENCE_OSIM}"
  "${BLENDER_SITE_DIR}"
)

mkdir -p "${JOBS_DIR}"

for required_path in "${required_paths[@]}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "ERROR: Required path does not exist:" >&2
    echo "  ${required_path}" >&2
    exit 1
  fi
done

if [[ ! -x "${BLENDER_EXECUTABLE}" ]]; then
  echo "ERROR: Blender executable was not found or is not executable:" >&2
  echo "  ${BLENDER_EXECUTABLE}" >&2
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Conda Python was not found:" >&2
  echo "  ${PYTHON_BIN}" >&2
  exit 1
fi

echo "Checking native worker dependencies and Redis..."

"${PYTHON_BIN}" - <<'PY'
import importlib
import os
import sys

required_modules = [
    "redis",
    "rq",
    "numpy",
    "pandas",
    "torch",
    "trimesh",
    "open3d",
    "opensim",
]

missing = []

for module_name in required_modules:
    try:
        importlib.import_module(module_name)
    except Exception as error:
        missing.append(f"{module_name}: {type(error).__name__}: {error}")

if missing:
    print("ERROR: Native worker dependency checks failed:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    raise SystemExit(1)

from redis import Redis

redis_url = os.environ["REDIS_URL"]

try:
    Redis.from_url(redis_url).ping()
except Exception as error:
    print(
        f"ERROR: Redis is not reachable at {redis_url}: "
        f"{type(error).__name__}: {error}",
        file=sys.stderr,
    )
    print(
        "Start the Redis/backend/frontend services before launching "
        "the native worker.",
        file=sys.stderr,
    )
    raise SystemExit(1)

print("Dependency imports: OK")
print("Redis connection: OK")
PY

cat <<EOF

Starting native SIPP worker

Project root:       ${PROJECT_ROOT}
Conda environment:  ${CONDA_ENV_NAME}
Python:             ${PYTHON_BIN}
Jobs:               ${JOBS_DIR}
Reference:          ${REFERENCE_DIR}
Blender:            ${BLENDER_EXECUTABLE}
Blender site:       ${BLENDER_SITE_DIR}
OpenSim Python:     ${OPENSIM_PYTHON}
Redis:              ${REDIS_URL}
Queue:              ${QUEUE_NAME}
Real SIPP enabled:  ${REAL_SIPP_ENABLED}

Press Ctrl+C to stop the worker.

EOF

cd "${PROJECT_ROOT}/worker"
exec "${PYTHON_BIN}" worker.py
