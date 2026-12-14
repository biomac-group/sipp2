#!/bin/sh
set -eu

export JOBS_DIR="${JOBS_DIR:-/data/jobs}"
export REFERENCE_DIR="${REFERENCE_DIR:-/data/reference}"
export SIPP_REPO_DIR="${SIPP_REPO_DIR:-${REFERENCE_DIR}}"

export HIT_DIR="${HIT_DIR:-${REFERENCE_DIR}/HIT}"
export SKEL_DIR="${SKEL_DIR:-${REFERENCE_DIR}/SKEL}"
export SMPL_FITTING_DIR="${SMPL_FITTING_DIR:-${REFERENCE_DIR}/SMPL-Fitting}"

export HIT_PYTHON="${HIT_PYTHON:-/usr/local/bin/python}"
export SMPL_FITTING_PYTHON="${SMPL_FITTING_PYTHON:-/opt/smpl-fitting-env/bin/python}"
export OPENSIM_PYTHON="${OPENSIM_PYTHON:-/opt/opensim-env/bin/python}"

export BLENDER_EXECUTABLE="${BLENDER_EXECUTABLE:-/usr/bin/blender}"
export BLENDER_SITE_DIR="${BLENDER_SITE_DIR:-/app/blender_site}"
export BLENDER_EXTRA_PYTHONPATH="${BLENDER_EXTRA_PYTHONPATH:-/app/vendor:/app}"

export SMPL_FITTING_BODY_MODELS_DIR="${SMPL_FITTING_BODY_MODELS_DIR:-${SMPL_FITTING_DIR}/data/body_models}"
export SMPL_FITTING_PRIOR_DIR="${SMPL_FITTING_PRIOR_DIR:-${SMPL_FITTING_DIR}/data/prior}"
export SMPLX_MODELS_PATH="${SMPLX_MODELS_PATH:-${SMPL_FITTING_DIR}/data/body_models}"

export REAL_SIPP_ENABLED="${REAL_SIPP_ENABLED:-true}"
export USE_BLENDER_FOR_BSIP="${USE_BLENDER_FOR_BSIP:-true}"
export HIT_DEVICE="${HIT_DEVICE:-cpu}"
export SKEL_DEVICE="${SKEL_DEVICE:-cpu}"

export REDIS_URL="${REDIS_URL:-redis://redis:6379/0}"
export QUEUE_NAME="${QUEUE_NAME:-sipp_jobs}"

mkdir -p "${JOBS_DIR}" /app/vendor

required_paths="
${REFERENCE_DIR}
${HIT_DIR}
${SKEL_DIR}
${SMPL_FITTING_DIR}
${SMPL_FITTING_BODY_MODELS_DIR}/smpl
${SMPL_FITTING_BODY_MODELS_DIR}/skel
${SMPL_FITTING_PRIOR_DIR}
${REFERENCE_DIR}/data/resources/unscaled_generic.osim
${REFERENCE_DIR}/data/resources/smpl_faces.npy
"

for required_path in ${required_paths}; do
  if [ ! -e "${required_path}" ]; then
    echo "ERROR: Required path is missing: ${required_path}" >&2
    echo "Run 'python3 scripts/setup.py check' on the host (see docs/EXTERNAL_ASSETS.md)." >&2
    exit 1
  fi
done

# Git LFS pointer files are text and should not reach the scientific worker.
if head -n 1 "${REFERENCE_DIR}/data/resources/smpl_faces.npy" 2>/dev/null \
  | grep -q "git-lfs.github.com/spec"; then
  echo "ERROR: smpl_faces.npy is still a Git LFS pointer." >&2
  echo "Run 'git lfs pull' on the host before starting the worker." >&2
  exit 1
fi

# Build LEAP's native extensions from the read-only reference mount
# inside a writable temporary folder, then copy the compiled package
# into /app/vendor.
LEAP_SOURCE="${HIT_DIR}/hit/external/leap"

if [ -d "${LEAP_SOURCE}" ]; then
  echo "Building LEAP native extensions..."

  rm -rf \
    /tmp/leap_src \
    /app/vendor/leap \
    /app/vendor/leap-*.dist-info

  cp -R "${LEAP_SOURCE}" /tmp/leap_src
  cd /tmp/leap_src

  "${HIT_PYTHON}" setup.py build_ext --inplace

  mkdir -p /app/vendor
  cp -R /tmp/leap_src/leap /app/vendor/leap

  echo "Validating LEAP native extensions..."

  PYTHONPATH="/app/vendor:${PYTHONPATH}" \
  "${HIT_PYTHON}" - <<'PYVERIFY'
import leap
from leap.tools.libmise import MISE
from leap.tools.libmesh import triangle_hash

print("LEAP:", leap.__file__)
print("MISE:", MISE)
print("triangle_hash:", triangle_hash.__file__)
print("LEAP native extension validation: OK")
PYVERIFY

else
  echo "ERROR: LEAP source folder not found: ${LEAP_SOURCE}" >&2
  exit 1
fi

cd /app

"${HIT_PYTHON}" - <<'PY'
import os
import sys

from redis import Redis

required = [
    "cv2",
    "hydra",
    "numpy",
    "omegaconf",
    "redis",
    "rq",
    "skimage",
    "torch",
    "torchvision",
    "trimesh",
]

for module_name in required:
    __import__(module_name)

Redis.from_url(os.environ["REDIS_URL"]).ping()

print("Linux worker dependency validation: OK")
print("Python:", sys.version)
print("Redis:", os.environ["REDIS_URL"])
print("Queue:", os.environ["QUEUE_NAME"])
print("SMPLX models:", os.environ["SMPLX_MODELS_PATH"])
PY

echo "Starting SIPP worker on queue ${QUEUE_NAME}..."
exec "${HIT_PYTHON}" worker.py
