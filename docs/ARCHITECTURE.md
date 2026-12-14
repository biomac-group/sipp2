# SIPP Web Application — Architecture

## 1. Overview

SIPP Web Application is an asynchronous scientific web service. The web backend accepts inputs and creates a job, while long-running scientific processing happens in a separate RQ worker.

```mermaid
flowchart LR
    USER[Browser] --> NGINX[Nginx :8080]
    NGINX --> FRONTEND[React / Vite frontend]
    NGINX --> BACKEND[FastAPI backend]
    BACKEND --> JOBS[(jobs_runtime)]
    BACKEND --> REDIS[(Redis / RQ)]
    REDIS --> WORKER[Scientific worker]
    WORKER --> JOBS
    WORKER --> GPU[Picture service]
    GPU --> SAM[SAM3D]
    GPU --> MHR[MHR → SMPL]
    BACKEND -. capabilities .-> GPU
    WORKER --> SCI[HIT / SKEL / SOMA / BSIP]
    WORKER --> OSIM[OpenSim]
    CLEANUP[Cleanup service] --> JOBS
```

## 2. Components

| Component | Main files | Responsibility |
|---|---|---|
| Frontend | `frontend/src/App.tsx`, `frontend/src/api.ts` | job form, validation, progress, previews, downloads, benchmark UI |
| Nginx | `nginx/default.conf` | serves frontend and proxies API/health requests |
| Backend | `backend/app/main.py` | upload validation, job creation/status/download API, access tokens |
| Backend security | `backend/app/security.py` | upload-size/type checks and request protection helpers |
| Redis/RQ | Docker `redis` service | asynchronous queue |
| Worker dispatcher | `worker/processor/job_runner.py` | selects the requested scientific workflow |
| Full SIPP pipeline | `worker/processor/sipp_web_pipeline.py` | HIT/SOMA/no-tissue workflows, SKEL, BSIP, OpenSim writing |
| Direct scaler | `worker/processor/direct_opensim_pipeline.py` | SMPL-marker-to-OpenSim `ScaleTool` path |
| SOMA registration | `worker/processor/soma_alignment.py` | participant-specific registration of SOMA S1 anatomy |
| SOMA BSIP | `worker/processor/soma_bsip.py` | tissue segmentation and segment inertial estimation |
| Picture service | `picture/service.py`, `picture/Dockerfile` | SAM3D and MHR-to-SMPL, NVIDIA GPU only (optional `picture` container) |
| Cleanup | `worker/cleanup.py` | 14-day job deletion |

## 3. Docker services

`docker-compose.yml` defines:

```text
nginx
frontend
backend
redis
worker       # profile: server
cleanup      # profile: server
picture      # profile: picture (optional)
```

`.env` selects the profiles (`COMPOSE_PROFILES`) and whether `docker-compose.gpu.yml` is added (`COMPOSE_FILE`); `scripts/setup.py` writes both.

Nginx publishes:

```text
host port 8080 → nginx port 80
```

Redis is exposed only on host loopback:

```text
127.0.0.1:6379
```

The worker and cleanup services share `jobs_runtime/` through `/data/jobs`.

## 4. Job creation and queue flow

The main creation endpoint is:

```text
POST /api/jobs
```

The backend:

1. validates mode, gender, mass, height, extensions, and upload sizes;
2. creates `jobs_runtime/<job-id>/`;
3. saves inputs under `inputs/`;
4. creates `status.json` with `status="queued"` and `created_at`;
5. enqueues `processor.run_job(job_id)` on `sipp_jobs`;
6. returns the job ID and a random access token.

The frontend polls:

```text
GET /api/jobs/<job-id>?token=<access-token>
```

A single worker currently listens to `sipp_jobs`, so queued jobs are processed sequentially.

## 5. Processing modes

### `PICTURE_OPENSIM`

Full SIPP image route:

```text
image
→ picture service
→ SAM3D
→ MHR → SMPL
→ height calibration
→ HIT / SOMA / no-tissue branch
→ SKEL where required
→ BSIP estimation
→ uploaded OpenSim model personalization
```

### `SMPL_OPENSIM`

Full SIPP SMPL route:

```text
SMPL
→ HIT / SOMA / no-tissue branch
→ SKEL where required
→ BSIP estimation
→ uploaded OpenSim model personalization
```

### `SMPL_DIRECT_OPENSIM`

Simplified direct route:

```text
SMPL
→ anatomical surface markers
→ static TRC
→ OpenSim ScaleTool
→ generic model scaled to participant
```

### `PICTURE_DIRECT_OPENSIM`

```text
image
→ SAM3D
→ MHR → SMPL
→ height calibration
→ anatomical surface markers
→ OpenSim ScaleTool
→ generic model scaled to participant
```

`SMPL_ONLY` still exists as a legacy internal/backend mode but is not presented as a separate option in the current UI.

## 6. Picture-service boundary

SAM3D and MHR-to-SMPL run in their own container, `picture` (built from `picture/`). Its Python environment (Python 3.12, PyTorch 2.8, Detectron2, MoGe, PyMomentum) does not fit into the worker image, and the service is optional: it only runs when the `picture` Compose profile is enabled.

The worker talks to it over a Unix socket in the shared `gpu_runtime/` folder:

```text
gpu_runtime/picture_gpu.sock        request/response, one JSON line each
gpu_runtime/picture_service.json    state, device (cuda/cpu), heartbeat every 30 s
gpu_runtime/jobs/<job-id>/results/  outputs, copied into the job folder and then deleted by the worker
```

The service reads the uploaded image from `jobs_runtime/` (mounted read-only). It uses the GPU when one is visible (`docker-compose.gpu.yml`) and the CPU otherwise.

The backend reads `picture_service.json` and reports it at `GET /api/capabilities`. The page disables the Picture modes when the service is not ready, and says that the step is slow when the service runs on the CPU. The backend also refuses new picture jobs while the service is not ready.

## 7. Job storage

Typical job layout:

```text
jobs_runtime/<job-id>/
├── inputs/
├── work/
├── outputs/
└── status.json
```

Full SIPP jobs can create outputs such as:

```text
personalized_model.osim
personalized_bsip.csv
raw_bsip_values.csv
processing_log.json
real_sipp_command.log
result_package.zip
```

Picture jobs can also create:

```text
outputs/step_previews/02_sam3d_reconstruction.png
outputs/picture_pipeline/
```

Direct OpenSim jobs create:

```text
personalized_model.osim
body_hull.obj
direct_scaling_preview.svg
direct_scale/static.trc
direct_scale/scale_factors.xml
direct_scale/opensim_scale.log
```

## 8. Status model

`status.json` is the shared job state between backend, worker, cleanup service, and frontend.

Important fields include:

```text
job_id
access_token
mode
gender
tissue_model
body_mass_kg
height_m
status
progress
current_step
steps
created_at
updated_at
outputs
error
```

Typical state transition:

```text
queued → processing → completed
                   ↘ failed
```

## 9. OpenSim direct-scaling architecture

`worker/processor/direct_opensim_pipeline.py` loads predefined SMPL landmark mappings from:

```text
reference/scripts/smpl_generic/vicon_smpl_mapping.py
```

Each OpenSim/Vicon marker corresponds to a fixed anatomical SMPL landmark/vertex. The 3-D marker coordinates are written into a static `.trc` file.

The pipeline then uses the OpenSim Python API:

```text
opensim.Model
opensim.ScaleTool
ModelScaler
```

with the generic model and `setup_scale.xml`. Marker aliases convert the measurement names expected by the setup file to the marker names written by the SMPL mapping.

OpenSim computes scale factors from anatomical marker distances and writes the personalized `.osim` model.

## 10. SOMA architecture

The SOMA path uses fixed S1 anatomical template geometry mounted read-only into the worker.

Main flow:

```text
participant fitted SKEL
→ set SKEL pose parameters to neutral
→ derive participant neutral joints
→ register SOMA S1 anatomy
→ aligned skin / muscle / skeleton layers
→ Blender segmentation
→ SOMA BSIP estimation
→ validation
→ OpenSim writing
```

For Picture + OpenSim with SOMA, participant hull-derived humerus/ulna/hand BSIPs are merged with SOMA trunk/lower-body BSIPs before a single body-mass normalization.

## 11. Body-frame conversion

`hull_bsip_to_opensim` (`reference/src/opensim/opensim_utils.py`) converts all hull-derived BSIPs from the SKEL/SMPL body frames to the OpenSim body frames (`skel_to_opensim_bsip`, CoM `R·c`, inertia `R·I·Rᵀ`), with a separate rotation for the T-pose arms.

SAM3D-derived full SIPP models use `arms_from_hull=True` for HIT/SOMA and keep the converted hull arms. Uploaded SMPL paths keep `arms_from_hull=False` and retain the OpenSim model's arm BSIPs.

See [Scientific Pipeline §10](SCIENTIFIC_PIPELINE.md#10-body-frame-conversion).

## 12. API routes

Current important routes:

```text
GET    /health
POST   /api/jobs
GET    /api/jobs/<job-id>
GET    /api/jobs/<job-id>/logs
GET    /api/jobs/<job-id>/preview/sam3d
GET    /api/jobs/<job-id>/download/<kind>
DELETE /api/jobs/<job-id>
```

Job routes require the per-job token.

There is no CAPTCHA/Turnstile integration in the current code.

## 13. Retention architecture

`worker/cleanup.py` runs in the `cleanup` container.

Current values:

```text
RETENTION_DAYS=14
CLEANUP_INTERVAL_SECONDS=3600
```

Each pass reads `status.json`, parses the original `created_at`, and deletes the complete job directory when:

```text
created_at <= now - 14 days
```

Retention is independent of download time and last-modified time.

## 14. Security boundaries

Current safeguards:

- random per-job access token;
- input extension/size validation;
- Nginx/FastAPI request-rate limits;
- Redis host port restricted to `127.0.0.1`;
- no direct browser access to worker or Redis;
- `no-new-privileges` on worker and cleanup containers;
- required UI acknowledgement before submission;
- automatic job cleanup.

The app itself serves plain HTTP. Put it behind a reverse proxy with HTTPS before exposing it beyond localhost (see [Setup](SETUP.md#exposing-it-beyond-localhost)).

## 15. Host-specific dependencies

Two host folders are mounted from paths set in `.env`, so they can live anywhere:

```text
SOMA_S1_HOST_DIR    SOMA S1 anatomy (default ./assets/soma_s1)
MRIGAIT_HOST_DIR    MRIgait benchmark data, only for the evaluation scripts
```

## 16. Related documentation

- [Setup](SETUP.md)
- [Scientific Pipeline](SCIENTIFIC_PIPELINE.md)
- [Development](DEVELOPMENT.md)
- [Troubleshooting](TROUBLESHOOTING.md)
