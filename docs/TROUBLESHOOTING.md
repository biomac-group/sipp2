# Troubleshooting

## 1. First checks

```bash
cd sipp2

docker compose ps
curl http://localhost:8080/health
docker compose logs --tail=100 backend
docker compose logs --tail=150 worker
```

For Picture modes also run:

```bash
docker compose logs --tail=100 picture
cat gpu_runtime/picture_service.json
curl http://localhost:8080/api/capabilities
```

## 2. UI still shows an old version

First confirm the frontend image actually built successfully. A failed TypeScript build leaves the previous image/container available, so a restart can appear successful while the old UI is still served.

Build explicitly:

```bash
docker compose build frontend
```

Then recreate:

```bash
docker compose up -d --force-recreate frontend nginx
```

If the built container is correct but the browser still shows old content, hard-refresh or test a private/incognito window.

## 3. Compose validation failure

Always validate before rebuilding:

```bash
docker compose --profile server config >/dev/null
```

An empty YAML mapping such as:

```yaml
build:
  context: ./frontend
  args:
```

is invalid. Remove the empty `args:` entry or provide a real mapping.

## 4. Job is `queued`

One worker is currently used, so a second job can legitimately remain queued while the first is processing.

Check queue length:

```bash
docker compose exec -T redis \
  redis-cli LLEN rq:queue:sipp_jobs
```

Check worker/RQ:

```bash
docker compose exec -T worker \
  rq info --url redis://redis:6379/0
```

Check worker logs:

```bash
docker compose logs --tail=150 worker
```

Healthy worker startup ends with:

```text
Listening on sipp_jobs
```

If the UI says queued but Redis queue length is `0`, inspect the job `status.json` and backend/worker logs. The job may have already been picked up, failed, or be stale from an older runtime state.

## 5. Worker startup appears slow

`worker/start_worker.sh` builds and validates LEAP native extensions before starting RQ. After worker recreation, wait until the log reaches:

```text
Listening on sipp_jobs
```

before concluding that queue processing is broken.

## 6. "Picture modes are unavailable on this server"

The page asks the backend (`/api/capabilities`) whether the picture service is ready. Check:

```bash
curl http://localhost:8080/api/capabilities
docker compose ps picture
docker compose logs --tail=100 picture
```

| `state` | Meaning | Fix |
|---|---|---|
| `not_installed` | The `picture` container is not running. | Check that `COMPOSE_PROFILES` in `.env` contains `picture` (re-run `python3 scripts/setup.py`), then `docker compose up -d --build`. |
| `missing_checkpoint` | The SAM 3D Body checkpoint is incomplete. | Put `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt` in `assets/sam-3d-body-dinov3/`, then `docker compose restart picture`. |
| `downloading` | First start: the detector and depth-model weights (about 3 GB) are being downloaded into the `picture_cache` volume. | Wait. |
| `error` | The download failed. | See the log; `docker compose restart picture` retries. |

## 7. SAM3D or MHR-to-SMPL fails

Inspect:

```bash
docker compose logs --tail=300 picture
```

Confirm:

- the input image exists and shows one person, fully visible;
- the SAM 3D Body checkpoint is complete (see above).

Without a GPU this step runs on the CPU. It is slow but should not fail; the worker waits up to an hour for it.

## 8. Picture height calibration fails

Both:

```text
PICTURE_OPENSIM
PICTURE_DIRECT_OPENSIM
```

require height between `1.20` and `2.30` m.

Check `status.json` for:

```text
canonical_smpl_height_m
requested_height_m
height_scale_factor
```

## 9. SOMA assets missing

Typical failure indicates `SOMA_S1_DIR` or one of its required files does not exist.

Verify the host mount in `docker-compose.yml` and inside the worker:

```bash
docker compose exec -T worker \
  find /data/soma_s1 -maxdepth 4 -type f | head
```

The SOMA path requires canonical/shot data and T-pose skin, muscle, and skeleton meshes.

## 10. SOMA/no-tissue rejects `.pkl`

For the full `SMPL + OpenSim (SIPP)` workflow, SOMA and No Internal Tissue Estimation currently require an `.npz` containing complete fitted geometry/vertices.

Use:

```text
SMPL .npz + SOMA
SMPL .npz + No Internal Tissue Estimation
```

or select HIT for parameter-based `.pkl` input.

This restriction is separate from the simplified **SMPL only** direct scaler, which contains parameter-only PKL reconstruction support.

## 11. Direct SMPL `.npz` has no vertices

Error:

```text
SMPL .npz does not contain 'vertices'
```

The direct `.npz` path expects a `vertices` array. A parameter-only NPZ must first be converted/reconstructed into the format expected by the direct pipeline.

## 12. Direct parameter-only `.pkl` pose size

The current direct implementation supports:

```text
63-value body pose
69-value standard SMPL body pose
66-value full root+body pose
72-value standard full pose
```

A 63-value body pose is padded with neutral left/right hand rotations before standard SMPL reconstruction.

If another layout is provided, inspect the PKL keys/shapes before changing the reconstruction logic.

## 13. Direct OpenSim ScaleTool failure

Inspect:

```text
jobs_runtime/<job-id>/outputs/direct_scale/opensim_scale.log
```

Also verify:

```text
reference/data/resources/unscaled_generic.osim
reference/scripts/smpl_generic/setup_scale.xml
reference/scripts/smpl_generic/vicon_smpl_mapping.py
reference/data/resources/smpl_faces.npy
```

`smpl_faces.npy` is not part of the repository. If it is missing, run `python3 scripts/setup.py install`, which creates it from the SMPL models.

OpenSim environment:

```bash
docker compose exec -T worker \
  /opt/opensim-env/bin/python -c 'import opensim; print(opensim.__file__)'
```

## 14. HIT/SKEL GPU failure

Host:

```bash
nvidia-smi
```

Worker:

```bash
docker compose exec -T worker nvidia-smi
```

HIT server device should be:

```text
cuda:0
```

SKEL server device is configured as:

```text
cuda
```

## 15. ChamferDistance/native extension failure

Check CUDA tools:

```bash
docker compose exec -T worker sh -lc '
which nvcc
nvcc --version
'
```

Restore dependencies (the pyTorchChamferDistance submodule of SMPL-Fitting):

```bash
python3 scripts/setup.py fetch-code
```

If necessary, clear only the failed extension cache before retrying; do not reinstall unrelated environments first.

## 16. Alignment validation failure

Inspect the job alignment report and determine whether the issue comes from:

```text
global scale
coordinate transformation
HIT output
SKEL fitting
```

Do not disable alignment validation merely to allow a failing model to continue.

## 17. BSIP validation failure

Inspect:

```text
outputs/processing_log.json
outputs/raw_bsip_values.csv
```

Failures such as non-finite mass/CoM/inertia usually indicate a geometry/segmentation problem in the relevant body segment rather than a Redis or web issue.

Two HIT messages come from the step that clips the tissues to the skin (`reference/src/bodyscan/clip_mesh.py`):

- `No module named 'manifold3d'`: the worker image is older than the code. Run `docker compose up -d --build`.
- `... of the tissue volume is not a closed mesh`: HIT returned a badly broken tissue mesh, and the job stops instead of continuing with missing tissue. Submit the photo again or use another one.

## 18. Arm values look wrong in Picture HIT/SOMA

Picture-derived HIT/SOMA uses hull arms and therefore should set:

```text
arms_from_hull=True
```

The OpenSim writer then applies the SKEL-to-OpenSim CoM/inertia axis transformation for humerus/ulna/hand segments.

Uploaded/avatar-style SIPP should keep:

```text
arms_from_hull=False
```

## 19. Permission denied in `jobs_runtime`

Docker-created job folders can be owned by root.

Inspect/delete through a container instead of recursively changing host permissions.

Example for a disposable test job:

```bash
docker compose exec -T -u root worker \
  rm -rf /data/jobs/<job-id>
```

## 20. Cleanup not using the new code

`cleanup` uses the same `sipp-worker:latest` image as `worker`.

After changing `worker/cleanup.py`, rebuild/recreate both:

```bash
docker compose build worker
docker compose up -d --force-recreate worker cleanup
```

Verify:

```bash
docker compose logs --tail=30 cleanup
```

Expected startup message includes:

```text
retention=14 days
```

## 21. Retention test

The cleanup service deletes complete job directories based on `created_at` after 14 days.

For testing, create a disposable fake job inside the container, run `cleanup.cleanup_expired_jobs()`, and confirm only that fake expired directory is removed.

Do not manipulate real participant jobs merely to test retention.

## 22. Backend health works but UI does not

Check Nginx:

```bash
docker compose logs --tail=100 nginx
```

Check frontend:

```bash
docker compose ps frontend
docker compose logs --tail=100 frontend
```

Validate:

```bash
docker compose --profile server config
```

## 23. Resetting Redis during development

Use only when intentionally discarding queue/history state:

```bash
docker compose exec -T redis redis-cli FLUSHDB
```

This removes RQ queue/history data in the selected Redis database. It does not delete `jobs_runtime/`.

Do not use it when active jobs must be preserved.

## 24. Debug by stage

Identify the failing stage before changing unrelated dependencies:

```text
Upload/API
Queue
Worker startup
SAM3D
MHR → SMPL
Height calibration
HIT
SKEL
SOMA registration
BSIP
SKEL → OpenSim body-frame conversion
OpenSim writing / ScaleTool
Packaging/download
Cleanup
```
