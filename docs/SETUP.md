# Setup in detail

The [README](../README.md) has the short version. This page explains each step, the optional parts, and everyday operation.

## Requirements

- Linux x86_64 with:
  - Docker Engine and Docker Compose v2.30 or newer;
  - `git` and Python 3.8+.
- About 40 GB of free disk space: the Docker images take about 33 GB and the downloads about 5 GB.
- An NVIDIA GPU with at least 8 GB of VRAM and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). SAM 3D Body, which reconstructs the body from the photo, runs only on CUDA. This step needs the most memory: it peaked at 6.8 GB in our test. The other steps need about 5 GB or less.

Tested on Ubuntu 24.04 with an RTX 4090.

Windows via WSL2 should work but is untested. Clone the repository and run every command inside the WSL2 terminal, not in PowerShell. macOS is not supported, because SAM 3D Body needs an NVIDIA GPU.

## Setup

### 1. Clone

```bash
git clone https://github.com/biomac-group/sipp2.git
cd sipp2
```

### 2. Download the models into `assets/`

Each download needs a free registration and acceptance of its licence; most of these licences are for non-commercial research only. Put the downloads into `assets/` as they are. File names don't matter, and zip files can stay zipped.

| Download | Where | Needed for |
|---|---|---|
| **SMPL** `SMPL_python_v.1.1.0.zip` | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) → Download → *SMPL for Python*, version 1.1.0 | everything |
| **SKEL** `skel_models_v1.1.zip` | [skel.is.tue.mpg.de](https://skel.is.tue.mpg.de) → Download | SMPL/Picture + OpenSim |
| **HIT** pretrained models | [hit.is.tue.mpg.de](https://hit.is.tue.mpg.de) → Download | HIT tissue model |
| **SAM 3D Body** checkpoint, folder `sam-3d-body-dinov3/` | [huggingface.co/facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) (request access first) | everything |
| **SKIM** dataset (SOMA anatomy) | [gvv-assets.mpi-inf.mpg.de/soma](https://gvv-assets.mpi-inf.mpg.de/soma) → register; see [External assets](EXTERNAL_ASSETS.md#soma-s1) | SOMA tissue model |

For SAM 3D Body, once access has been granted, run:

```bash
pip install -U huggingface_hub
hf auth login
hf download facebook/sam-3d-body-dinov3 --local-dir assets/sam-3d-body-dinov3
```

Or download `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt` from the *Files* tab into that folder.

### 3. Run the setup script

```bash
python3 scripts/setup.py
```

The script does four things:

1. Fetches the pinned third-party code (SKEL, SMPL-Fitting).
2. Installs your downloads into `reference/`.
3. Writes `.env`, which turns on the GPU.
4. Checks the result.

Lines marked `[FAIL]` must be fixed. `[WARN]` lines tell you which optional parts are missing. Run the script again whenever you add a download.

### 4. Start

```bash
docker compose up -d --build
```

The first build takes 20–40 minutes. Then open **<http://localhost:8080>**.

On its first start, the picture service downloads the person-detector and depth-model weights (about 3 GB). The page accepts jobs once that is done.

## Everyday use

| Command | What it does |
|---|---|
| `docker compose ps` | shows what is running |
| `docker compose logs -f worker` | follows a job (for the Picture modes: `docker compose logs -f picture`) |
| `docker compose stop` | stops the app |
| `docker compose up -d` | starts it again |
| `docker compose down` | stops it and removes the containers; jobs are kept |

To update to a new version:

```bash
git pull
python3 scripts/setup.py
docker compose up -d --build
```

Jobs are stored in `jobs_runtime/`. They are deleted automatically after 14 days; `RETENTION_DAYS` of the `cleanup` service in `docker-compose.yml` sets this. Users can also delete their own job from the result page.

## GPU detection

`scripts/setup.py` detects whether Docker can use an NVIDIA GPU. If it can't, `check` reports a `[FAIL]`: SAM 3D Body runs only on CUDA, so no job can run. If detection fails although the GPU works in Docker, run `python3 scripts/setup.py --gpu yes`.

## Without some of the downloads

| Missing | Effect |
|---|---|
| SAM 3D Body | Nothing works; it is required. The page says that the picture service is missing its checkpoint. |
| SOMA S1 | SOMA jobs fail. Choose HIT or *No internal tissue estimation*. |
| HIT | HIT jobs fail. Choose SOMA or *No internal tissue estimation*. |
| SMPL, SKEL | Nothing works; both are required. |

## If something doesn't work

- `python3 scripts/setup.py check` lists what is missing.
- `docker compose logs worker` shows the error. Use `picture` or `backend` instead of `worker` for those services.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) covers the common cases.

## Exposing it beyond localhost

The app listens on port 8080 on all network interfaces and has no login. Each job is protected only by a random access token.

Before you make it reachable from other machines, put it behind your own reverse proxy with HTTPS and, if needed, access control. [ARCHITECTURE.md](ARCHITECTURE.md) lists the security measures that are already in place.
