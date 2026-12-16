FROM python:3.10.16-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/vendor:/app:/data/reference:/data/reference/HIT:/data/reference/SKEL:/data/reference/SMPL-Fitting

# -----------------------------------------------------------------------------
# Native Linux x86_64 system dependencies
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    blender \
    build-essential \
    cmake \
    gcc \
    g++ \
    gfortran \
    git \
    libboost-all-dev \
    libegl1 \
    libeigen3-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libice6 \
    libopengl0 \
    libsm6 \
    libspatialindex-dev \
    libxext6 \
    libxi6 \
    libxkbcommon0 \
    libxrender1 \
    ninja-build \
    python3-pip \
    python3-venv \
    python3.11-dev \
    && rm -rf /var/lib/apt/lists/*


# -----------------------------------------------------------------------------
# CUDA development toolkit for SKEL ChamferDistance JIT extension
# -----------------------------------------------------------------------------
#
# Debian Bookworm provides CUDA 11.8.  The -gcc compatibility package also
# provides cuda-gcc/cuda-g++ backed by GCC 11 for nvcc compilation.
RUN sed -i \
    's/Components: main/Components: main contrib non-free non-free-firmware/' \
    /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       nvidia-cuda-toolkit-gcc \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr \
    CC=/usr/bin/cuda-gcc \
    CXX=/usr/bin/cuda-g++ \
    TORCH_CUDA_ARCH_LIST=8.6+PTX

# Blender from Debian Bookworm uses Python 3.11. Fail during the build rather
# than creating an incompatible /app/blender_site directory.
RUN blender --background --python-expr \
    "import sys; print('Blender Python:', sys.version); assert sys.version_info[:2] == (3, 11), sys.version"

COPY sitecustomize.py /app/sitecustomize.py
COPY constraints-main.txt /app/constraints-main.txt
COPY requirements.txt /app/requirements.txt

# -----------------------------------------------------------------------------
# Main worker environment: RQ, HIT and web-pipeline orchestration
# -----------------------------------------------------------------------------
RUN python -m pip install --upgrade \
    "pip<26" \
    "setuptools<70" \
    wheel

RUN python -m pip install "numpy==1.23.5"

RUN python -m pip install --no-build-isolation "chumpy==0.70"

RUN python -m pip install \
    "torch==1.13.1+cu117" \
    "torchvision==0.14.1+cu117" \
    "torchaudio==0.13.1" \
    --extra-index-url https://download.pytorch.org/whl/cu117

RUN python -m pip install \
    -c /app/constraints-main.txt \
    -r /app/requirements.txt

# MarilynKeller/mesh is kept separate because it compiles native extensions
# and needs NumPy/Cython to be installed first.
RUN python -m pip install --no-build-isolation \
    "git+https://github.com/MarilynKeller/mesh.git"

RUN python -m pip install --force-reinstall "numpy==1.23.5"

RUN python - <<'PY'
from importlib.metadata import version
import numpy
import torch

assert numpy.__version__ == "1.23.5", numpy.__version__
assert torch.__version__.startswith("1.13.1"), torch.__version__

for package in [
    "chumpy",
    "numpy",
    "omegaconf",
    "opencv-python-headless",
    "pytorch-lightning",
    "redis",
    "rq",
    "scikit-image",
    "torch",
    "torchvision",
    "trimesh",
]:
    print(f"{package}: {version(package)}")
PY

# -----------------------------------------------------------------------------
# Isolated SMPL-Fitting environment
# -----------------------------------------------------------------------------
RUN python -m venv /opt/smpl-fitting-env \
    && /opt/smpl-fitting-env/bin/python -m pip install --upgrade \
       "pip<26" \
       "setuptools<70" \
       wheel \
    && /opt/smpl-fitting-env/bin/python -m pip install \
       "numpy==1.23.5" \
    && /opt/smpl-fitting-env/bin/python -m pip install \
       --no-build-isolation \
       "chumpy==0.70" \
    && /opt/smpl-fitting-env/bin/python -m pip install \
       "torch==1.13.1+cu117" \
       "torchvision==0.14.1+cu117" \
       "torchaudio==0.13.1" \
       --extra-index-url https://download.pytorch.org/whl/cu117 \
    && /opt/smpl-fitting-env/bin/python -m pip install \
       "matplotlib==3.7.5" \
       "open3d==0.19.0" \
       "pandas==2.2.3" \
       "plotly==6.0.0" \
       "pyyaml==6.0.2" \
       "pyzmq==26.2.1" \
       "scikit-learn==1.5.2" \
       "scipy==1.15.1" \
       "tqdm==4.67.1" \
       "trimesh==4.6.2" \
       "smplx"

RUN /opt/smpl-fitting-env/bin/python - <<'PY'
import numpy
import open3d
import torch

assert numpy.__version__ == "1.23.5", numpy.__version__
print("SMPL-Fitting NumPy:", numpy.__version__)
print("SMPL-Fitting Open3D:", open3d.__version__)
print("SMPL-Fitting Torch:", torch.__version__)
PY

ENV SMPL_FITTING_PYTHON=/opt/smpl-fitting-env/bin/python

# -----------------------------------------------------------------------------
# Blender Python 3.11 dependencies
#
# These packages are installed into a separate target folder and explicitly
# inserted into sys.path by sipp_web_pipeline.py. They do not modify Blender's
# own installation.
# -----------------------------------------------------------------------------
RUN mkdir -p /app/blender_site

RUN /usr/bin/python3 -m pip install \
    --break-system-packages \
    --target /app/blender_site \
    "cffi==1.17.1" \
    "manifold3d==4.0.0" \
    "mapbox-earcut==1.0.3" \
    "numpy==1.26.4" \
    "pandas==2.2.3" \
    "rtree==1.3.0" \
    "scikit-image==0.24.0" \
    "scipy==1.14.1" \
    "shapely==2.0.7" \
    "trimesh==4.6.2" \
    "zstandard==0.23.0"

# Install MeshFix without pulling PyVista/VTK. segment.py uses MeshFix.points
# and MeshFix.faces directly, so PyVista is not required.
RUN /usr/bin/python3 -m pip install \
    --break-system-packages \
    --target /app/blender_site \
    --no-deps \
    pymeshfix

RUN /usr/bin/python3 -m pip install \
    --break-system-packages \
    --target /app/blender_site \
    "torch==2.2.2+cpu" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu

RUN blender --background --python-expr \
    "import sys; sys.path.insert(0, '/app/blender_site'); import numpy, pandas, scipy, torch, trimesh, pymeshfix, skimage, manifold3d; print('Blender dependency validation: OK'); print('NumPy:', numpy.__version__); print('Torch:', torch.__version__)"

ENV BLENDER_EXECUTABLE=/usr/bin/blender \
    BLENDER_SITE_DIR=/app/blender_site

# -----------------------------------------------------------------------------
# Isolated OpenSim environment
# -----------------------------------------------------------------------------
# OpenSim 4.6 requires Python 3.11 or newer.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       python3.11 \
       python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/opensim-env \
    && /opt/opensim-env/bin/python -m pip install --upgrade \
       "pip<26" \
       setuptools \
       wheel \
    && /opt/opensim-env/bin/python -m pip install \
       "numpy==2.1.3" \
       "pandas==2.2.3" \
       "scipy" \
       "opensim==4.6"

RUN /opt/opensim-env/bin/python - <<'PYVERIFY'
import sys
import numpy
import pandas
import opensim

print("OpenSim Python:", sys.version)
print("NumPy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("OpenSim import: OK")
PYVERIFY

RUN /opt/opensim-env/bin/python - <<'PY'
import numpy
import opensim
import pandas

print("OpenSim NumPy:", numpy.__version__)
print("OpenSim module:", opensim.__file__)
print("OpenSim pandas:", pandas.__version__)
PY

ENV OPENSIM_PYTHON=/opt/opensim-env/bin/python

# -----------------------------------------------------------------------------
# Worker source
# -----------------------------------------------------------------------------
COPY . /app

RUN mkdir -p /app/vendor \
    && chmod +x /app/start_worker.sh \
    && python -m py_compile \
       /app/worker.py \
       /app/processor/job_runner.py \
       /app/processor/sipp_web_pipeline.py

CMD ["sh", "/app/start_worker.sh"]
