#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/sipp-webapp"

PY="reference/MHR/.pixi/envs/default/bin/python"

BASE_OSIM="/data/mrigait_empkins/results/P01/gait/addB-ignore_phys/Models/match_markers_but_ignore_physics.osim"

declare -A VIEWS=(
  [back_oblique]="S02B0023"
  [back]="S02B0028"
  [side_2]="S02B0036"
  [front_oblique_2]="S02B0041"
)

for VIEW in \
  back_oblique \
  back \
  side_2 \
  front_oblique_2
do

    SOURCE="${VIEWS[$VIEW]}"
    JOB="eval_p01_${VIEW}"

    echo
    echo "============================================================"
    echo "P01 | $VIEW | $SOURCE"
    echo "============================================================"

    # Create exact height-calibration status
    VIEW="$VIEW" SOURCE="$SOURCE" JOB="$JOB" "$PY" - <<'PY'
import json
import os
from pathlib import Path
import numpy as np

view = os.environ["VIEW"]
source = os.environ["SOURCE"]
job = os.environ["JOB"]

height_m = 1.67

vertices = np.load(
    Path("reference/sam-3d-body/eval_smpl_outputs/P01")
    / source
    / "canonical_smpl_vertices.npy"
)

canonical_height = float(
    vertices[:, 1].max() -
    vertices[:, 1].min()
)

scale = height_m / canonical_height

status = {
    "job_id": job,
    "mode": "SMPL_OPENSIM",
    "status": "queued",
    "progress": 0,
    "current_step": "Evaluation job prepared",

    "gender": "female",
    "body_mass_kg": 72.4,

    "height_m": height_m,
    "requested_height_m": height_m,
    "canonical_smpl_height_m": canonical_height,
    "height_scale_factor": scale,

    "evaluation": True,
    "participant": "P01",
    "view": view,
    "source_view": source,
}

out = Path("/tmp") / f"{job}_status.json"
out.write_text(json.dumps(status, indent=2))

print(
    f"canonical height = {canonical_height:.9f} m | "
    f"scale = {scale:.9f}"
)
PY

    # Prepare job
    docker compose --profile server exec -T worker sh -lc "
        rm -rf /data/jobs/$JOB
        mkdir -p /data/jobs/$JOB/inputs

        cp \
        '$BASE_OSIM' \
        /data/jobs/$JOB/inputs/input_model.osim
    "

    docker compose --profile server cp \
      "reference/sam-3d-body/eval_smpl_outputs/P01/$SOURCE/fitted_smpl.npz" \
      "worker:/data/jobs/$JOB/inputs/input_smpl.npz"

    docker compose --profile server cp \
      "/tmp/${JOB}_status.json" \
      "worker:/data/jobs/$JOB/status.json"

    # Run SIPP.
    # If BSIP validation fails, record it and continue to next view.
    if docker compose --profile server exec -T worker python - <<PY
from processor.job_runner import run_job
run_job("$JOB")
print("✓ SIPP completed: $JOB")
PY
    then
        echo "✓ Valid SIPP result: $VIEW"
    else
        echo
        echo "✗ INVALID SIPP/BSIP: $VIEW"
        echo "Skipping inverse dynamics."
        echo
        continue
    fi

    # Run identical Trial1 ID
    if docker compose --profile server exec -T worker \
      /opt/opensim-env/bin/python \
      /app/run_id_p01_benchmark.py \
      --participant P01 \
      --trial 1 \
      --lowpass-f 15 \
      --osim-file "/data/jobs/$JOB/outputs/personalized_model.osim"
    then

        docker compose --profile server exec -T worker sh -lc "
            cp \
            /data/jobs/benchmark_results/P01/Trial1_mode2.sto \
            /data/jobs/$JOB/outputs/Trial1_ID.sto
        "

        echo "✓ ID completed: $VIEW"

    else
        echo "✗ ID failed: $VIEW"
    fi

done

echo
echo "============================================================"
echo "Remaining P01 views finished"
echo "============================================================"
