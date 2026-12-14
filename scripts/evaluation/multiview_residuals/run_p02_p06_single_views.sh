#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/sipp-webapp"

PY="reference/MHR/.pixi/envs/default/bin/python"

VIEW_ORDER=(
    front
    front_oblique_1
    side_1
    back_oblique
    back
    side_2
    front_oblique_2
)

declare -A SUFFIX=(
    [front]="0001"
    [front_oblique_1]="0010"
    [side_1]="0016"
    [back_oblique]="0023"
    [back]="0028"
    [side_2]="0036"
    [front_oblique_2]="0041"
)

get_metadata() {
    case "$1" in
        P02) echo "male 72.2 1.77" ;;
        P03) echo "female 64.0 1.65" ;;
        P04) echo "male 88.5 1.77" ;;
        P05) echo "male 86.5 1.79" ;;
        P06) echo "female 44.0 1.47" ;;
        *) return 1 ;;
    esac
}

echo "============================================================"
echo "P02-P06 SINGLE-VIEW RESIDUAL EVALUATION"
echo "Participants: 5"
echo "Views each:    7"
echo "Total jobs:    35"
echo "============================================================"

for P in P02 P03 P04 P05 P06
do
    read -r GENDER MASS HEIGHT <<< "$(get_metadata "$P")"

    BASE_OSIM="/data/mrigait_empkins/results/$P/gait/addB-ignore_phys/Models/match_markers_but_ignore_physics.osim"

    echo
    echo "############################################################"
    echo "$P | $GENDER | ${MASS} kg | ${HEIGHT} m"
    echo "############################################################"

    for VIEW in "${VIEW_ORDER[@]}"
    do
        ENDING="${SUFFIX[$VIEW]}"

        SOURCE_PATH="$(
            find "reference/sam-3d-body/eval_smpl_outputs/$P" \
                -mindepth 1 \
                -maxdepth 1 \
                -type d \
                -name "*${ENDING}" \
                | head -1
        )"

        if [ -z "$SOURCE_PATH" ]; then
            echo
            echo "✗ $P / $VIEW: source folder missing"
            continue
        fi

        SOURCE="$(basename "$SOURCE_PATH")"

        NPZ="$SOURCE_PATH/fitted_smpl.npz"
        VERTS="$SOURCE_PATH/canonical_smpl_vertices.npy"

        JOB="$(echo "eval_${P}_${VIEW}" | tr '[:upper:]' '[:lower:]')"

        echo
        echo "============================================================"
        echo "$P | $VIEW | $SOURCE"
        echo "JOB: $JOB"
        echo "============================================================"

        # --------------------------------------------------
        # Prepare status with exact canonical height
        # --------------------------------------------------

        P="$P" \
        VIEW="$VIEW" \
        SOURCE="$SOURCE" \
        JOB="$JOB" \
        GENDER="$GENDER" \
        MASS="$MASS" \
        HEIGHT="$HEIGHT" \
        VERTS="$VERTS" \
        "$PY" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np

participant = os.environ["P"]
view = os.environ["VIEW"]
source = os.environ["SOURCE"]
job = os.environ["JOB"]

gender = os.environ["GENDER"]
mass = float(os.environ["MASS"])
height = float(os.environ["HEIGHT"])

vertices = np.load(os.environ["VERTS"])

canonical_height = float(
    vertices[:, 1].max()
    - vertices[:, 1].min()
)

scale = height / canonical_height

status = {
    "job_id": job,
    "mode": "SMPL_OPENSIM",
    "status": "queued",
    "progress": 0,
    "current_step": "Single-view evaluation job prepared",

    "gender": gender,
    "body_mass_kg": mass,

    "height_m": height,
    "requested_height_m": height,
    "canonical_smpl_height_m": canonical_height,
    "height_scale_factor": scale,

    "evaluation": True,
    "participant": participant,

    "evaluation_type": "single_view",
    "view": view,
    "source_view": source,
}

out = Path("/tmp") / f"{job}_status.json"

out.write_text(
    json.dumps(
        status,
        indent=2,
    )
)

print(
    f"canonical height = {canonical_height:.9f} m"
)

print(
    f"height scale     = {scale:.9f}"
)
PY

        # --------------------------------------------------
        # Prepare controlled job
        # --------------------------------------------------

        docker compose --profile server exec -T worker sh -lc "
            rm -rf /data/jobs/$JOB

            mkdir -p \
                /data/jobs/$JOB/inputs

            cp \
                '$BASE_OSIM' \
                /data/jobs/$JOB/inputs/input_model.osim
        "

        docker compose --profile server cp \
            "$NPZ" \
            "worker:/data/jobs/$JOB/inputs/input_smpl.npz"

        docker compose --profile server cp \
            "/tmp/${JOB}_status.json" \
            "worker:/data/jobs/$JOB/status.json"

        # --------------------------------------------------
        # SIPP
        # --------------------------------------------------

        if docker compose --profile server exec -T worker python - <<PY
from processor.job_runner import run_job

run_job("$JOB")

print("✓ SIPP completed: $JOB")
PY
        then
            echo "✓ VALID SIPP: $P / $VIEW"

        else
            echo
            echo "✗ INVALID/FAILED SIPP: $P / $VIEW"

            docker compose --profile server exec -T worker sh -lc "
                grep -E \
                '\"status\"|\"current_step\"|\"error\"' \
                /data/jobs/$JOB/status.json \
                2>/dev/null || true
            "

            echo "Skipping inverse dynamics."
            continue
        fi

        # --------------------------------------------------
        # Trial 1 inverse dynamics
        # --------------------------------------------------

        if docker compose --profile server exec -T worker \
            /opt/opensim-env/bin/python \
            /app/run_id_p01_benchmark.py \
            --participant "$P" \
            --trial 1 \
            --lowpass-f 15 \
            --osim-file \
            "/data/jobs/$JOB/outputs/personalized_model.osim"
        then

            # Benchmark script uses the same Trial1_mode2.sto
            # filename each run. Preserve it immediately.

            docker compose --profile server exec -T worker sh -lc "
                cp \
                /data/jobs/benchmark_results/$P/Trial1_mode2.sto \
                /data/jobs/$JOB/outputs/Trial1_ID.sto
            "

            echo "✓ ID completed: $P / $VIEW"

        else
            echo
            echo "✗ ID FAILED: $P / $VIEW"
            continue
        fi

        # --------------------------------------------------
        # Residual calculation
        # --------------------------------------------------

        echo
        echo "--- RESIDUALS: $P / $VIEW ---"

        python3 \
            scripts/evaluation/multiview_residuals/compute_residuals.py \
            "jobs_runtime/$JOB/outputs/Trial1_ID.sto" \
            --mass "$MASS" \
            --height "$HEIGHT" \
            | tee \
            "jobs_runtime/$JOB/outputs/residual_metrics.txt"

    done
done

echo
echo "============================================================"
echo "P02-P06 SINGLE-VIEW BATCH FINISHED"
echo "============================================================"
