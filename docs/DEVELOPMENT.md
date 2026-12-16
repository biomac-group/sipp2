# Development Guide

## 1. Branch policy

Development happens on `main`.

Normal workflow:

```bash
git switch main
git pull origin main
```

Avoid keeping divergent deployment branches unless there is a clear maintained reason to do so.

## 2. Main directories

```text
backend/      FastAPI
frontend/     React/TypeScript
worker/       RQ worker and scientific processing
scripts/      host services, integration and evaluation utilities
reference/    scientific repositories/assets
docs/         technical documentation
nginx/        reverse proxy
```

Runtime directories:

```text
jobs_runtime/
gpu_runtime/
```

must not be committed.

## 3. Important source files

Backend:

```text
backend/app/main.py
backend/app/config.py
backend/app/security.py
backend/app/storage.py
```

Frontend:

```text
frontend/src/App.tsx
frontend/src/api.ts
frontend/src/ParticipantResidualScatter.tsx
frontend/src/allTrialsResidualData.ts
```

Worker:

```text
worker/processor/job_runner.py
worker/processor/sipp_web_pipeline.py
worker/processor/direct_opensim_pipeline.py
worker/processor/soma_alignment.py
worker/processor/soma_bsip.py
worker/cleanup.py
```

Picture service (own container, `picture` profile):

```text
picture/service.py               socket server, state file
picture/export_sam3d_output.py   image → SAM3D (MHR parameters, preview)
picture/sam3d_npz_to_smpl.py     MHR → SMPL, canonical height
picture/Dockerfile               pinned SAM 3D Body, MHR, MoGe, Detectron2
```

After changing anything in `picture/`: `docker compose up -d --build picture`.

OpenSim arm conversion:

```text
reference/src/opensim/opensim_utils.py
```

Direct-marker mapping:

```text
reference/scripts/smpl_generic/vicon_smpl_mapping.py
reference/scripts/smpl_generic/setup_scale.xml
```

## 4. Build checks

Python syntax:

```bash
python3 -m compileall -q backend worker scripts
```

Frontend:

```bash
cd frontend
npm ci
npm run build
```

Compose:

```bash
docker compose --profile server config >/dev/null
```

## 5. Rebuild rules

Frontend change:

```bash
docker compose build frontend
docker compose up -d --force-recreate frontend nginx
```

Backend change:

```bash
docker compose build backend
docker compose up -d --force-recreate backend nginx
```

Worker or cleanup change:

```bash
docker compose build worker
docker compose up -d --force-recreate worker cleanup
```

Picture GPU-service change:

- stop/restart the host process;
- Docker rebuild is not enough.

## 6. Job debugging

Queue:

```bash
docker compose exec -T redis redis-cli LLEN rq:queue:sipp_jobs
```

RQ state:

```bash
docker compose exec -T worker \
  rq info --url redis://redis:6379/0
```

Worker:

```bash
docker compose logs --tail=200 worker
```

Backend:

```bash
docker compose logs --tail=100 backend
```

Newest job state should be inspected through its `status.json` rather than assuming a UI `queued` label means the worker is broken.

## 7. Data and secrets

Never commit:

```text
.env
jobs_runtime/
gpu_runtime/
participant images
participant SMPL/PKL/NPZ files
job access tokens
private credentials
local evaluation datasets
```

Small binary resources that may be redistributed are committed as normal files; the repository does not use Git LFS. Never commit licence-restricted models or third-party code (SMPL, SKEL, HIT checkpoints, SMPL-Fitting, SOMA) or participant data; add them to `scripts/setup.py`, `assets/README.md` and [External Assets](EXTERNAL_ASSETS.md) instead.

Before committing:

```bash
git status --short
git diff --check
git diff --stat
```

Stage intended files explicitly. Avoid `git add .` on the server because runtime/evaluation data can be present beside the source tree.

## 8. Scientific change testing

For full SIPP changes, verify at least:

```text
submission
queue pickup
HIT/SOMA/no-tissue branch
SKEL where applicable
alignment validation
BSIP validation
arm handling
OpenSim output
result package
```

For Picture modes also verify:

```text
picture service (NVIDIA GPU)
SAM3D preview
MHR → SMPL
height calibration
```

For direct modes verify:

```text
SMPL vertex loading/reconstruction
marker mapping
TRC generation
OpenSim ScaleTool execution
personalized_model.osim
```

## 9. External scientific repositories

`reference/` contains the SIPP and HIT code and resources. SKEL and SMPL-Fitting are cloned into it at pinned commits by `scripts/setup.py fetch-code` (changes to SKEL: `patches/skel-sipp-webapp.patch`). SAM 3D Body and MHR are cloned at pinned commits inside the picture image (`picture/Dockerfile`).

Do not edit an external repository in place and then forget the change: put it in a patch under `patches/`, or in the SIPP integration scripts in `picture/`.

## 10. Local development

The final deployment target is Linux/NVIDIA. Web-only frontend/backend work can still be developed locally, but the scientific worker depends on Linux/CUDA/OpenSim/Blender and server-side reference assets.

Do not assume successful web-only local development is equivalent to a successful scientific server deployment.
