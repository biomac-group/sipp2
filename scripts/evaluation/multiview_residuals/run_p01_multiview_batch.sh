#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/sipp-webapp"

PY="reference/MHR/.pixi/envs/default/bin/python"

BASE_OSIM="/data/mrigait_empkins/results/P01/gait/addB-ignore_phys/Models/match_markers_but_ignore_physics.osim"

echo "============================================================"
echo "Preparing P01 multi-view averaged-beta models"
echo "============================================================"

"$PY" - <<'PY'
from pathlib import Path
import json
import numpy as np
import torch
import smplx

ROOT = Path(
    "reference/sam-3d-body/eval_smpl_outputs/P01"
)

OUT_ROOT = Path(
    "reference/sam-3d-body/eval_multiview_outputs/P01"
)

HEIGHT_M = 1.67
MASS_KG = 72.4

VIEWS = {
    "front": "S02B0001",
    "front_oblique_1": "S02B0010",
    "side_1": "S02B0016",
    "back_oblique": "S02B0023",
    "back": "S02B0028",
    "side_2": "S02B0036",
    "front_oblique_2": "S02B0041",
}

CONFIGS = {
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

# ---------------------------------------------------------
# Fixed nuisance-parameter anchor = FRONT
# ---------------------------------------------------------

front_path = (
    ROOT
    / VIEWS["front"]
    / "fitted_smpl.npz"
)

with np.load(front_path) as data:
    anchor = {
        key: np.asarray(data[key]).copy()
        for key in data.files
    }

# ---------------------------------------------------------
# Same female SMPL model used by MHR -> SMPL conversion
# ---------------------------------------------------------

model_path = Path(
    "reference/SMPL-Fitting/data/body_models/smpl/"
    "SMPL_FEMALE_chumpyfree.pkl"
)

if not model_path.exists():
    raise FileNotFoundError(model_path)

smpl_model = smplx.SMPL(
    model_path=str(model_path)
)

for config, view_names in CONFIGS.items():

    print()
    print("=" * 65)
    print(config)
    print("views:", ", ".join(view_names))
    print("=" * 65)

    beta_list = []

    source_ids = []

    for view_name in view_names:

        source_id = VIEWS[view_name]
        source_ids.append(source_id)

        path = (
            ROOT
            / source_id
            / "fitted_smpl.npz"
        )

        with np.load(path) as data:
            beta = (
                np.asarray(data["betas"])
                .reshape(1, 10)
                .astype(np.float32)
            )

        beta_list.append(beta)

    # -----------------------------------------------------
    # Average SHAPE only
    # -----------------------------------------------------

    averaged_betas = (
        np.mean(
            np.stack(beta_list, axis=0),
            axis=0,
        )
        .astype(np.float32)
    )

    out_dir = OUT_ROOT / config

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        out_dir / "fitted_smpl.npz",

        betas=averaged_betas,

        # Fixed front-view anchor for every experiment
        body_pose=anchor["body_pose"].astype(np.float32),

        global_orient=anchor[
            "global_orient"
        ].astype(np.float32),

        transl=anchor["transl"].astype(np.float32),
    )

    # -----------------------------------------------------
    # Canonical height from averaged identity
    # -----------------------------------------------------

    with torch.no_grad():

        output = smpl_model(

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
        output.vertices[0]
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

    scale = HEIGHT_M / canonical_height

    job = f"eval_p01_{config}"

    status = {
        "job_id": job,
        "mode": "SMPL_OPENSIM",
        "status": "queued",
        "progress": 0,
        "current_step":
            "Multi-view evaluation job prepared",

        "gender": "female",
        "body_mass_kg": MASS_KG,

        "height_m": HEIGHT_M,
        "requested_height_m": HEIGHT_M,

        "canonical_smpl_height_m":
            canonical_height,

        "height_scale_factor": scale,

        "evaluation": True,
        "participant": "P01",

        "evaluation_type":
            "multiview_beta_average",

        "number_of_views":
            len(view_names),

        "configuration":
            config,

        "view_names":
            view_names,

        "source_views":
            source_ids,

        "anchor_view":
            VIEWS["front"],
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
        f"canonical height = "
        f"{canonical_height:.9f} m"
    )

    print(
        f"height scale     = "
        f"{scale:.9f}"
    )

    print(
        f"beta norm        = "
        f"{np.linalg.norm(averaged_betas):.6f}"
    )

print()
print("✓ All averaged-beta inputs prepared")
PY


CONFIGS=(
    mv2_front_back_oblique
    mv2_front_obliques
    mv3_front_back_back_oblique
    mv3_front_front_obliques
    mv5_no_sides
    mv7_all
)


for CONFIG in "${CONFIGS[@]}"
do

    JOB="eval_p01_${CONFIG}"

    NPZ="reference/sam-3d-body/eval_multiview_outputs/P01/${CONFIG}/fitted_smpl.npz"

    STATUS="/tmp/${JOB}_status.json"

    echo
    echo "============================================================"
    echo "RUNNING: $CONFIG"
    echo "JOB:     $JOB"
    echo "============================================================"

    # -----------------------------------------------------
    # Clean controlled job
    # -----------------------------------------------------

    docker compose --profile server exec -T worker sh -lc "
        rm -rf /data/jobs/$JOB

        mkdir -p \
        /data/jobs/$JOB/inputs

        cp \
        '$BASE_OSIM' \
        /data/jobs/$JOB/inputs/input_model.osim
    "

    # -----------------------------------------------------
    # Averaged SMPL
    # -----------------------------------------------------

    docker compose --profile server cp \
        "$NPZ" \
        "worker:/data/jobs/$JOB/inputs/input_smpl.npz"

    docker compose --profile server cp \
        "$STATUS" \
        "worker:/data/jobs/$JOB/status.json"

    # -----------------------------------------------------
    # Real SIPP
    # -----------------------------------------------------

    if docker compose --profile server exec -T worker python - <<PY
from processor.job_runner import run_job

run_job("$JOB")

print("✓ SIPP completed: $JOB")
PY
    then

        echo "✓ VALID SIPP: $CONFIG"

    else

        echo
        echo "✗ SIPP / BSIP FAILED: $CONFIG"
        echo "Skipping inverse dynamics."
        echo

        continue
    fi

    # -----------------------------------------------------
    # Trial 1 inverse dynamics
    # -----------------------------------------------------

    if docker compose --profile server exec -T worker \
        /opt/opensim-env/bin/python \
        /app/run_id_p01_benchmark.py \
        --participant P01 \
        --trial 1 \
        --lowpass-f 15 \
        --osim-file \
        "/data/jobs/$JOB/outputs/personalized_model.osim"
    then

        # IMPORTANT:
        # benchmark always writes Trial1_mode2.sto,
        # so preserve it before next configuration.

        docker compose --profile server exec -T worker sh -lc "
            cp \
            /data/jobs/benchmark_results/P01/Trial1_mode2.sto \
            /data/jobs/$JOB/outputs/Trial1_ID.sto
        "

        echo "✓ ID completed: $CONFIG"

    else

        echo
        echo "✗ ID FAILED: $CONFIG"
        echo

        continue
    fi

    # -----------------------------------------------------
    # Show residual immediately
    # -----------------------------------------------------

    echo
    echo "--- RESIDUALS: $CONFIG ---"

    python3 \
        scripts/evaluation/multiview_residuals/compute_residuals.py \
        "jobs_runtime/$JOB/outputs/Trial1_ID.sto" \
        --mass 72.4 \
        --height 1.67

done


echo
echo "============================================================"
echo "✓ P01 MULTI-VIEW BATCH FINISHED"
echo "============================================================"
