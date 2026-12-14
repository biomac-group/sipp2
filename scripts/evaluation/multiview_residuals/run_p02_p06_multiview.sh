#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/sipp-webapp"

PY="reference/MHR/.pixi/envs/default/bin/python"

CONFIGS=(
    mv2_front_back
    mv2_front_back_oblique
    mv2_front_obliques
    mv3_front_back_back_oblique
    mv3_front_front_obliques
    mv5_no_sides
    mv7_all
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
echo "P02-P06 MULTI-VIEW RESIDUAL EVALUATION"
echo "Participants:   5"
echo "Configurations: 7"
echo "Total jobs:     35"
echo "============================================================"

for P in P02 P03 P04 P05 P06
do

    read -r GENDER MASS HEIGHT <<< "$(get_metadata "$P")"

    PLOW="$(echo "$P" | tr '[:upper:]' '[:lower:]')"

    BASE_OSIM="/data/mrigait_empkins/results/$P/gait/addB-ignore_phys/Models/match_markers_but_ignore_physics.osim"

    echo
    echo "############################################################"
    echo "$P | $GENDER | ${MASS} kg | ${HEIGHT} m"
    echo "############################################################"

    for CONFIG in "${CONFIGS[@]}"
    do

        JOB="eval_${PLOW}_${CONFIG}"

        OUT_DIR="reference/sam-3d-body/eval_multiview_outputs/$P/$CONFIG"

        NPZ="$OUT_DIR/fitted_smpl.npz"

        STATUS="/tmp/${JOB}_status.json"

        echo
        echo "============================================================"
        echo "$P | $CONFIG"
        echo "JOB: $JOB"
        echo "============================================================"

        # --------------------------------------------------
        # Resume protection
        # --------------------------------------------------

        if [ -f "jobs_runtime/$JOB/outputs/Trial1_ID.sto" ]; then

            echo "✓ Already completed: $JOB"

            if [ ! -f "jobs_runtime/$JOB/outputs/residual_metrics.txt" ]; then

                python3 \
                    scripts/evaluation/multiview_residuals/compute_residuals.py \
                    "jobs_runtime/$JOB/outputs/Trial1_ID.sto" \
                    --mass "$MASS" \
                    --height "$HEIGHT" \
                    | tee \
                    "jobs_runtime/$JOB/outputs/residual_metrics.txt"
            else
                cat \
                    "jobs_runtime/$JOB/outputs/residual_metrics.txt"
            fi

            continue
        fi

        # --------------------------------------------------
        # Prepare averaged-beta SMPL
        # --------------------------------------------------

        if ! \
        P="$P" \
        CONFIG="$CONFIG" \
        JOB="$JOB" \
        GENDER="$GENDER" \
        MASS="$MASS" \
        HEIGHT="$HEIGHT" \
        "$PY" - <<'PY'
import json
import os
from pathlib import Path

import numpy as np
import torch
import smplx


participant = os.environ["P"]
config = os.environ["CONFIG"]
job = os.environ["JOB"]

gender = os.environ["GENDER"]
mass = float(os.environ["MASS"])
height = float(os.environ["HEIGHT"])


VIEW_SUFFIX = {
    "front": "0001",
    "front_oblique_1": "0010",
    "side_1": "0016",
    "back_oblique": "0023",
    "back": "0028",
    "side_2": "0036",
    "front_oblique_2": "0041",
}


CONFIG_VIEWS = {

    "mv2_front_back": [
        "front",
        "back",
    ],

    "mv2_front_back_oblique": [
        "front",
        "back_oblique",
    ],

    "mv2_front_obliques": [
        "front_oblique_1",
        "front_oblique_2",
    ],

    "mv3_front_back_back_oblique": [
        "front",
        "back",
        "back_oblique",
    ],

    "mv3_front_front_obliques": [
        "front",
        "front_oblique_1",
        "front_oblique_2",
    ],

    "mv5_no_sides": [
        "front",
        "front_oblique_1",
        "back_oblique",
        "back",
        "front_oblique_2",
    ],

    "mv7_all": [
        "front",
        "front_oblique_1",
        "side_1",
        "back_oblique",
        "back",
        "side_2",
        "front_oblique_2",
    ],
}


if config not in CONFIG_VIEWS:
    raise ValueError(
        f"Unknown configuration: {config}"
    )


ROOT = Path(
    "reference/sam-3d-body/eval_smpl_outputs"
) / participant

OUT_ROOT = Path(
    "reference/sam-3d-body/eval_multiview_outputs"
) / participant

out_dir = OUT_ROOT / config

out_dir.mkdir(
    parents=True,
    exist_ok=True,
)


def find_view(view_name):

    suffix = VIEW_SUFFIX[view_name]

    matches = sorted(
        p
        for p in ROOT.iterdir()
        if (
            p.is_dir()
            and p.name.endswith(suffix)
        )
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"{participant} / {view_name}: "
            f"expected one *{suffix} directory, "
            f"found {len(matches)}"
        )

    npz = matches[0] / "fitted_smpl.npz"

    if not npz.exists():
        raise FileNotFoundError(npz)

    return matches[0]


# ----------------------------------------------------------
# Fixed FRONT anchor
# ----------------------------------------------------------

front_dir = find_view("front")

with np.load(
    front_dir / "fitted_smpl.npz"
) as data:

    anchor = {
        key: np.asarray(data[key]).copy()
        for key in data.files
    }


# ----------------------------------------------------------
# Load betas for requested views
# ----------------------------------------------------------

view_names = CONFIG_VIEWS[config]

beta_list = []
source_views = []

for view_name in view_names:

    source_dir = find_view(view_name)

    source_views.append(
        source_dir.name
    )

    with np.load(
        source_dir / "fitted_smpl.npz"
    ) as data:

        beta = (
            np.asarray(
                data["betas"]
            )
            .reshape(1, 10)
            .astype(np.float32)
        )

    beta_list.append(beta)


# ----------------------------------------------------------
# Average SHAPE ONLY
# ----------------------------------------------------------

averaged_betas = (
    np.mean(
        np.stack(
            beta_list,
            axis=0,
        ),
        axis=0,
    )
    .astype(np.float32)
)


np.savez_compressed(

    out_dir / "fitted_smpl.npz",

    betas=averaged_betas,

    # Fixed front-view nuisance parameters.
    body_pose=anchor[
        "body_pose"
    ].astype(np.float32),

    global_orient=anchor[
        "global_orient"
    ].astype(np.float32),

    transl=anchor[
        "transl"
    ].astype(np.float32),
)


# ----------------------------------------------------------
# Participant-specific sex SMPL model
# ----------------------------------------------------------

model_file = (
    "SMPL_FEMALE_chumpyfree.pkl"
    if gender == "female"
    else "SMPL_MALE_chumpyfree.pkl"
)

model_path = (
    Path(
        "reference/SMPL-Fitting/"
        "data/body_models/smpl"
    )
    / model_file
)

if not model_path.exists():
    raise FileNotFoundError(
        model_path
    )


smpl_model = smplx.SMPL(
    model_path=str(model_path)
)


# ----------------------------------------------------------
# Canonical identity height
# Zero pose / orientation / translation
# ----------------------------------------------------------

with torch.no_grad():

    canonical_output = smpl_model(

        betas=torch.as_tensor(
            averaged_betas,
            dtype=torch.float32,
        ),

        body_pose=torch.zeros(
            (1, 69),
            dtype=torch.float32,
        ),

        global_orient=torch.zeros(
            (1, 3),
            dtype=torch.float32,
        ),

        transl=torch.zeros(
            (1, 3),
            dtype=torch.float32,
        ),
    )


vertices = (
    canonical_output
    .vertices[0]
    .detach()
    .cpu()
    .numpy()
)


np.save(
    out_dir
    / "canonical_smpl_vertices.npy",
    vertices,
)


canonical_height = float(
    vertices[:, 1].max()
    - vertices[:, 1].min()
)

height_scale = (
    height
    / canonical_height
)


# ----------------------------------------------------------
# Save reproducibility metadata
# ----------------------------------------------------------

definition = {

    "participant": participant,

    "configuration": config,

    "evaluation_type":
        "multiview_beta_average",

    "number_of_views":
        len(view_names),

    "view_names":
        view_names,

    "source_views":
        source_views,

    "anchor_view":
        front_dir.name,

    "averaged_parameters": [
        "betas"
    ],

    "fixed_from_anchor": [
        "body_pose",
        "global_orient",
        "transl",
    ],

    "gender":
        gender,

    "body_mass_kg":
        mass,

    "height_m":
        height,

    "canonical_smpl_height_m":
        canonical_height,

    "height_scale_factor":
        height_scale,

    "averaged_betas":
        averaged_betas.reshape(-1).tolist(),
}


(
    out_dir
    / "multiview_definition.json"
).write_text(
    json.dumps(
        definition,
        indent=2,
    )
)


# ----------------------------------------------------------
# Worker status
# ----------------------------------------------------------

status = {

    "job_id":
        job,

    "mode":
        "SMPL_OPENSIM",

    "status":
        "queued",

    "progress":
        0,

    "current_step":
        "Multi-view evaluation job prepared",

    "gender":
        gender,

    "body_mass_kg":
        mass,

    "height_m":
        height,

    "requested_height_m":
        height,

    "canonical_smpl_height_m":
        canonical_height,

    "height_scale_factor":
        height_scale,

    "evaluation":
        True,

    "participant":
        participant,

    "evaluation_type":
        "multiview_beta_average",

    "number_of_views":
        len(view_names),

    "configuration":
        config,

    "view_names":
        view_names,

    "source_views":
        source_views,

    "anchor_view":
        front_dir.name,
}


status_path = (
    Path("/tmp")
    / f"{job}_status.json"
)

status_path.write_text(
    json.dumps(
        status,
        indent=2,
    )
)


print(
    "views:",
    ", ".join(view_names),
)

print(
    "sources:",
    ", ".join(source_views),
)

print(
    f"canonical height = "
    f"{canonical_height:.9f} m"
)

print(
    f"height scale     = "
    f"{height_scale:.9f}"
)

print(
    f"beta norm        = "
    f"{np.linalg.norm(averaged_betas):.6f}"
)
PY
        then

            echo "✗ INPUT PREPARATION FAILED: $P / $CONFIG"
            continue

        fi


        # --------------------------------------------------
        # Prepare controlled OpenSim job
        # --------------------------------------------------

        if ! docker compose --profile server exec -T worker sh -lc "
            rm -rf /data/jobs/$JOB

            mkdir -p \
                /data/jobs/$JOB/inputs

            cp \
                '$BASE_OSIM' \
                /data/jobs/$JOB/inputs/input_model.osim
        "
        then
            echo "✗ JOB PREPARATION FAILED: $JOB"
            continue
        fi


        if ! docker compose --profile server cp \
            "$NPZ" \
            "worker:/data/jobs/$JOB/inputs/input_smpl.npz"
        then
            echo "✗ SMPL COPY FAILED: $JOB"
            continue
        fi


        if ! docker compose --profile server cp \
            "$STATUS" \
            "worker:/data/jobs/$JOB/status.json"
        then
            echo "✗ STATUS COPY FAILED: $JOB"
            continue
        fi


        # --------------------------------------------------
        # Real SIPP pipeline
        # --------------------------------------------------

        if docker compose --profile server exec -T worker python - <<PY
from processor.job_runner import run_job

run_job("$JOB")

print(
    "✓ SIPP completed: $JOB"
)
PY
        then

            echo "✓ VALID SIPP: $P / $CONFIG"

        else

            echo
            echo "✗ INVALID/FAILED SIPP: $P / $CONFIG"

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

            # run_id benchmark uses the same mode2 output
            # name each time. Preserve it immediately.

            docker compose --profile server exec -T worker sh -lc "
                cp \
                /data/jobs/benchmark_results/$P/Trial1_mode2.sto \
                /data/jobs/$JOB/outputs/Trial1_ID.sto
            "

            echo "✓ ID completed: $P / $CONFIG"

        else

            echo
            echo "✗ ID FAILED: $P / $CONFIG"

            continue
        fi


        # --------------------------------------------------
        # Residual metrics
        # --------------------------------------------------

        echo
        echo "--- RESIDUALS: $P / $CONFIG ---"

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
echo "✓ P02-P06 MULTI-VIEW BATCH FINISHED"
echo "============================================================"
