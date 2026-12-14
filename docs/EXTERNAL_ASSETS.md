# External code and model files

SIPP Web builds on several body models and research codebases whose licences do **not** allow them to be redistributed in this repository. Each user has to obtain them from the original source and accept the licence there, and put them in `assets/`. `scripts/setup.py` puts everything in the place the services expect and checks the result.

Licence summaries below are for orientation only; the licence text on each project page is what applies. Most of these licences are for **non-commercial research use**.

## Overview

| What | Where to get it | Installed to | Needed for |
|---|---|---|---|
| SMPL body model v1.1.0 | <https://smpl.is.tue.mpg.de> (register) → *SMPL for Python*, `SMPL_python_v.1.1.0.zip` | `reference/SKEL/models/smpl/`, `reference/SMPL-Fitting/data/body_models/smpl/` | all modes |
| SKEL model v1.1 | <https://skel.is.tue.mpg.de> (register) → `skel_models_v1.1.zip` | `reference/SKEL/models/skel_models_v1.1/` | SMPL/Picture + OpenSim |
| SKEL code | <https://github.com/MarilynKeller/SKEL>, pinned commit + `patches/skel-sipp-webapp.patch` | `reference/SKEL/` (cloned by `setup.py`) | SMPL/Picture + OpenSim |
| SMPL-Fitting code + pyTorchChamferDistance submodule | <https://github.com/gambimar/SMPL-Fitting> (fork of DavidBoja/SMPL-Fitting), pinned commit | `reference/SMPL-Fitting/` (cloned by `setup.py`) | SMPL/Picture + OpenSim |
| HIT pretrained models | <https://hit.is.tue.mpg.de> (register) → *Download* tab, pretrained `hit_male` / `hit_female` | `reference/HIT/pretrained/` | HIT tissue model |
| SOMA anatomy, subject S1 of the SKIM dataset | <https://gvv-assets.mpi-inf.mpg.de/soma> (register) → SKIM dataset; see [SOMA S1](#soma-s1) | stays in `assets/` (the S1 folder; a zip or tar is unpacked to `assets/soma_s1/`) (`SOMA_S1_HOST_DIR`), mounted at `/data/soma_s1` | SOMA tissue model (optional) |
| SAM 3D Body checkpoint | <https://huggingface.co/facebook/sam-3d-body-dinov3> (gated: request access) | stays in `assets/sam-3d-body-dinov3/` (`SAM3D_CHECKPOINT_HOST_DIR`), mounted into the `picture` container | Picture modes |
| SAM 3D Body, MHR, MoGe, Detectron2 code | GitHub, pinned commits in `picture/Dockerfile` | inside the `picture` image | Picture modes |
| MHR model assets | MHR GitHub release v1.2.2 (Apache-2.0) | inside the `picture` image | Picture modes |
| ViTDet person detector, MoGe-2 depth model weights | downloaded by the `picture` service on first start | Docker volume `picture_cache` | Picture modes |
| MRIgait study data | not public | host folder `MRIGAIT_HOST_DIR` | benchmark scripts only |

Code that **is** included in this repository, with its own licence kept in place: HIT (`reference/HIT/LICENSE.txt`) and LEAP (`reference/HIT/hit/external/leap/LICENSE.txt`). See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Setup

Requirements on the host: `git`, Python ≥ 3.8 (standard library only), and Git LFS for the few small binaries in this repository (`git lfs pull`).

1. Download, after registering and accepting each licence, into `assets/`:
   - `SMPL_python_v.1.1.0.zip` (SMPL website, *SMPL for Python* → version 1.1.0, the one with male, female **and neutral** models);
   - `skel_models_v1.1.zip` (SKEL website);
   - the HIT pretrained models (HIT website, *Download* tab), as a zip or as a folder that contains `hit_male/` and `hit_female/`, each with `config.yaml` and `ckpts/*.ckpt`;
   - optionally the SAM 3D Body checkpoint, as the folder `sam-3d-body-dinov3/` (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`);
   - the SKIM dataset for the SOMA tissue model (below), as downloaded or unpacked.

2. Run:

   ```bash
   python3 scripts/setup.py
   ```

   This finds the downloads in `assets/` by their content and runs `fetch-code`, `install`, `configure` and `check`. Every step can be re-run, and each is also available on its own (`python3 scripts/setup.py check`, ...). Files kept outside `assets/` can be named explicitly: `--smpl`, `--skel` and `--hit-pretrained` accept a `.zip` or an unpacked folder; `SOMA_S1_HOST_DIR` and `SAM3D_CHECKPOINT_HOST_DIR` can be set in `.env`.

3. Read the check at the end. `[FAIL]` lines must be fixed before the worker can run. `[WARN]` lines need a look:
   - **missing** (SOMA, SAM 3D Body): that optional part is off;
   - **checksum differs from the validated file:** you have a different release of a model than the one the pipeline was validated with;
   - **not readable by this user:** the folder belongs to another account. Docker may still be able to read it.

   Add `--strict` to treat warnings as errors.

## What `configure` does

It writes four values into `.env` (creating it from `.env.example` if needed) and leaves all other lines alone:

- `COMPOSE_FILE`: adds `docker-compose.gpu.yml` when an NVIDIA GPU is usable from Docker (`nvidia-smi` works and Docker has the `nvidia` runtime). Override with `--gpu yes|no`.
- `COMPOSE_PROFILES`: `server`, plus `picture` when the SAM 3D Body checkpoint is complete.
- `SOMA_S1_HOST_DIR`, `SAM3D_CHECKPOINT_HOST_DIR`: set to the folders found in `assets/`, if any.

## What `fetch-code` does

- Clones `MarilynKeller/SKEL` at commit `1ef2815c2dd52127073e411960b51bca9d317f09` and applies `patches/skel-sipp-webapp.patch`. The patch only makes the SKEL alignment example read the device from `SKEL_DEVICE` instead of hard-coding `cuda:0`, plus one whitespace line.
- Clones `gambimar/SMPL-Fitting` at commit `049c7e03a86da13f364647564c5337427757a042`, without changes, and initialises its `pyTorchChamferDistance` submodule (DavidBoja/pyTorchChamferDistance). SMPL-Fitting needs that submodule when a GPU is available; without it the SKEL refit step fails. The repository also includes the SMPLify GMM pose prior (`data/prior/gmm_08.pkl`) and FAUST demo scans, which the fork distributes.

The SKEL licence does not allow redistributing its code. That is why it is cloned here, not vendored.

## What `install` does

- SMPL: copies `basicmodel_{f,m,neutral}_lbs_10_207_0_v1.1.0.pkl` as `SMPL_{FEMALE,MALE,NEUTRAL}.pkl` into `reference/SKEL/models/smpl/` and `reference/SMPL-Fitting/data/body_models/smpl/`. These are real copies, because `reference/` is bind-mounted into the worker and links leaving the mount would break.
- SKEL: copies the `skel_models_v1.1/` folder and links `SMPL-Fitting/data/body_models/skel` to it with a relative link inside `reference/`.
- HIT: copies `hit_male/` and `hit_female/` into `reference/HIT/pretrained/`. The `pretrained_{male,female}_smpl.ckpt` files are copied if present, but they are only used for re-training HIT, not for inference.

## SOMA S1

The SOMA tissue model registers the anatomy of one subject ("S1") onto each participant. The anatomy comes from the **SKIM dataset** released with SOMA (Alvarado et al., ECCV 2026; code: <https://github.com/edualvarado/SOMA>, MIT). The dataset itself is a separate download at <https://gvv-assets.mpi-inf.mpg.de/soma>: register there and accept its licence terms.

Put the download into `assets/` as it is: the zip or tar, the unpacked dataset folder, or only its `S1/` folder. `scripts/setup.py` finds subject S1 by its content. From a zip or tar it unpacks only the S1 files SOMA uses into `assets/soma_s1/`; a folder stays where it is. In both cases `SOMA_S1_HOST_DIR` in `.env` points at the S1 folder, which is mounted read-only at `/data/soma_s1`. The other subjects and the motion data are not used.

Required files, relative to `SOMA_S1_HOST_DIR`:

```text
canonical.npz
shot_001.npz
layers/tpose/skin_layer_tpose_modified.obj
layers/tpose/musc_mesh-S1-TPose.obj
layers/tpose/skel_mesh-S1-TPose.obj
```

All of these except `skin_layer_tpose_modified.obj` are part of SKIM. The checksums in `scripts/setup.py` were taken from an earlier SKIM release; `check` reports a v2 file as *differs from the validated file*.

`skin_layer_tpose_modified.obj` is a locally modified version of the S1 T-pose skin layer and is **not** in SKIM. TODO (maintainers): document how it was produced (ideally as a step in `scripts/setup.py`) and re-validate the SOMA results against SKIM v2. Until then, `check` warns about the missing file and SOMA jobs fail; HIT and *No internal tissue estimation* work.

## Migrating an existing installation

Older versions of this repository tracked the SMPL, SKEL and HIT files directly, and ran the picture service as a host process with its own conda environments. Pulling this version deletes the model files from `reference/`. Save them first and reinstall them afterwards:

```bash
mkdir -p assets
cp -a reference/SKEL/models/smpl             assets/smpl
cp -a reference/SKEL/models/skel_models_v1.1 assets/skel_models_v1.1
cp -a reference/HIT/pretrained               assets/hit_pretrained
# Picture modes: reuse the checkpoint of the old host installation
cp -a reference/sam-3d-body/checkpoints/sam-3d-body-dinov3 assets/sam-3d-body-dinov3

git pull            # or: git merge / git switch to this version

python3 scripts/setup.py
docker compose up -d --build
```

Then stop the old host picture service (`pkill -f picture_gpu_service.py`); the `picture` container replaces it. `reference/sam-3d-body/` and `reference/MHR/` are no longer used and can be deleted once the Picture modes work.

`assets/` is ignored by git, except for its README.
