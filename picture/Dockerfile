# Picture service: front image -> SAM 3D Body -> MHR -> SMPL.
#
# The code of SAM 3D Body, MHR and MoGe is cloned at pinned commits while the
# image is built. The SAM 3D Body checkpoint is NOT part of the image: it is
# gated on Hugging Face, so every user downloads it and puts it in
# assets/sam-3d-body-dinov3/, which docker-compose mounts at /checkpoints.
#
# The same image runs on a GPU (docker-compose.gpu.yml) and on CPU only.

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    # Preview rendering without a display or GPU.
    PYOPENGL_PLATFORM=osmesa \
    # Downloaded detector / depth weights live in the picture_cache volume.
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    FVCORE_CACHE=/cache/fvcore

RUN apt-get update && apt-get install -y --no-install-recommends \
       build-essential \
       git \
       libgl1 \
       libglib2.0-0 \
       libosmesa6 \
       && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.6 kernels; the same wheels run on CPU-only hosts.
RUN pip install \
       "torch==2.8.0" "torchvision==0.23.0" \
       --index-url https://download.pytorch.org/whl/cu126

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt \
    # pyrender 0.1.45 pins PyOpenGL 3.1.0, which predates Python 3.12 and
    # OSMesa fixes; the newer release works with it.
    && pip install --no-deps "PyOpenGL==3.1.9"

# --- Pinned third-party code ---------------------------------------------------
ARG SAM3D_COMMIT=b5c765a0d89d789985e186d396315e7590887b94
ARG MHR_COMMIT=137525d1f27011afe65e475b9b3071518d43f954
ARG MHR_ASSETS_RELEASE=v1.2.2
ARG MOGE_COMMIT=74fbce054ebed49800de42d0ad0e83495065719a
ARG DETECTRON2_COMMIT=a1ce2f956a1d2212ad672e3c47d53405c2fe4312

# Detectron2 without its CUDA kernels: the ViTDet detector only needs the
# torchvision operators, which run on GPU and CPU.
RUN FORCE_CUDA=0 pip install --no-build-isolation --no-deps \
       "git+https://github.com/facebookresearch/detectron2.git@${DETECTRON2_COMMIT}"

RUN pip install "git+https://github.com/microsoft/MoGe.git@${MOGE_COMMIT}"

RUN git clone https://github.com/facebookresearch/sam-3d-body.git /opt/sam-3d-body \
    && git -C /opt/sam-3d-body checkout --quiet "${SAM3D_COMMIT}" \
    && rm -rf /opt/sam-3d-body/.git

RUN git clone https://github.com/facebookresearch/MHR.git /opt/MHR \
    && git -C /opt/MHR checkout --quiet "${MHR_COMMIT}" \
    && pip install --no-deps /opt/MHR \
    && cd /opt/MHR \
    && python -m mhr.download_assets --release "${MHR_ASSETS_RELEASE}" --dest /opt/MHR \
    && rm -rf /opt/MHR/.git /opt/MHR/*.zip

# pyrender imports pyglet, which needs libGLU even for off-screen rendering.
RUN apt-get update && apt-get install -y --no-install-recommends libglu1-mesa \
    && rm -rf /var/lib/apt/lists/*

# --- SIPP integration ------------------------------------------------------------
COPY export_sam3d_output.py /app/export_sam3d_output.py
COPY sam3d_npz_to_smpl.py /app/sam3d_npz_to_smpl.py
COPY smpl_loading.py /app/smpl_loading.py
COPY service.py /app/service.py

RUN python -m py_compile /app/*.py \
    && python -c "import detectron2, moge, mhr, pymomentum.solver, smplx, pyrender; pyrender.IntrinsicsCamera; pyrender.OffscreenRenderer(64, 64); print('picture image: imports and off-screen rendering OK')"

WORKDIR /app
CMD ["python", "-u", "/app/service.py"]
