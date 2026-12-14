from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
import torch
import smplx


HOME = Path.home()
ROOT = HOME / "sipp-webapp"
OLD = HOME / "hiwi" / "mrigait_empkins"

PRED_ROOT = Path("eval_smpl_outputs")
OUT_DIR = PRED_ROOT / "bodyscan_accuracy_all_views"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(
    0,
    str(OLD / "SMPL-Fitting"),
)
from landmarks import SMPL_INDEX_LANDMARKS


# ---------------------------------------------------------
# Authoritative participant information
# ---------------------------------------------------------

PARTICIPANTS = {
    "P01": {
        "sex": "F",
        "age": 26,
        "height_m": 1.67,
        "mass_kg": 72.4,
    },
    "P02": {
        "sex": "M",
        "age": 28,
        "height_m": 1.77,
        "mass_kg": 72.2,
    },
    "P03": {
        "sex": "F",
        "age": 26,
        "height_m": 1.65,
        "mass_kg": 64.0,
    },
    "P04": {
        "sex": "M",
        "age": 27,
        "height_m": 1.77,
        "mass_kg": 88.5,
    },
    "P05": {
        "sex": "M",
        "age": 30,
        "height_m": 1.79,
        "mass_kg": 86.5,
    },
    "P06": {
        "sex": "F",
        "age": 26,
        "height_m": 1.47,
        "mass_kg": 44.0,
    },
}


VIEW_LABELS = {
    "0001": "front",
    "0010": "front_oblique_1",
    "0016": "side_1",
    "0023": "back_oblique",
    "0028": "back",
    "0036": "side_2",
    "0041": "front_oblique_2",
}

VIEW_ORDER = list(VIEW_LABELS.keys())


# Same distal definition used in our previous
# core-vs-extremity analysis.
DISTAL_WORDS = [
    "Dactylion",
    "Digit II",
    "Metacarpal",
    "Radial Styloid",
    "Ulnar Styloid",
    "Calcaneous",
    "Malleolus",
    "Sphyrion",
    "Metatarsal",
]


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


def smpl_model_path(sex):
    filename = (
        "SMPL_FEMALE_chumpyfree.pkl"
        if sex == "F"
        else "SMPL_MALE_chumpyfree.pkl"
    )

    return (
        ROOT
        / "reference"
        / "SMPL-Fitting"
        / "data"
        / "body_models"
        / "smpl"
        / filename
    )


models = {
    sex: smplx.SMPL(
        model_path=str(smpl_model_path(sex))
    ).to(device)
    for sex in ["F", "M"]
}


def load_reference(participant, sex):
    """
    Reconstruct the participant's loose body-scan SMPL
    reference in zero pose.

    We keep the global scale stored by Markus's
    body-scan fitting pipeline.
    """

    path = (
        OLD
        / "results"
        / participant
        / "bodyhull"
        / "smpl_fit"
        / "body"
        / "loose"
        / "bodyscan_ignored_segments.npz"
    )

    data = np.load(
        path,
        allow_pickle=True,
    )

    betas = torch.as_tensor(
        data["shape"],
        dtype=torch.float32,
        device=device,
    ).reshape(1, -1)[:, :10]

    with torch.no_grad():
        output = models[sex](
            betas=betas,
            body_pose=torch.zeros(
                (1, 69),
                dtype=torch.float32,
                device=device,
            ),
            global_orient=torch.zeros(
                (1, 3),
                dtype=torch.float32,
                device=device,
            ),
            transl=torch.zeros(
                (1, 3),
                dtype=torch.float32,
                device=device,
            ),
        )

    vertices = (
        output.vertices[0]
        .detach()
        .cpu()
        .numpy()
    )

    reference_scale = float(
        np.asarray(data["scale"]).reshape(-1)[0]
    )

    vertices = vertices * reference_scale

    return (
        vertices,
        reference_scale,
    )


def get_view_code(folder_name):
    match = re.search(
        r"B(\d{4})$",
        folder_name,
    )

    if not match:
        raise ValueError(
            f"Cannot determine view from {folder_name}"
        )

    return match.group(1)


def read_fitting_error(path):
    if not path.exists():
        return np.nan

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    value = data.get(
        "fitting_error",
        np.nan,
    )

    try:
        arr = np.asarray(
            value,
            dtype=float,
        ).reshape(-1)

        if len(arr):
            return float(arr[0])

    except Exception:
        pass

    return np.nan


def metric_stats(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


rows = []

reference_cache = {}


for participant, info in PARTICIPANTS.items():

    sex = info["sex"]
    measured_height = info["height_m"]

    reference, reference_scale = load_reference(
        participant,
        sex,
    )

    reference_height = float(
        np.ptp(reference[:, 1])
    )

    reference_centered = (
        reference
        - reference.mean(axis=0)
    )

    reference_cache[participant] = (
        reference_centered,
        reference_height,
        reference_scale,
    )

    participant_dir = (
        PRED_ROOT / participant
    )

    view_dirs = sorted(
        p
        for p in participant_dir.iterdir()
        if p.is_dir()
    )

    for view_dir in view_dirs:

        view_code = get_view_code(
            view_dir.name
        )

        if view_code not in VIEW_LABELS:
            continue

        vertices_path = (
            view_dir
            / "canonical_smpl_vertices.npy"
        )

        if not vertices_path.exists():
            print(
                "MISSING:",
                vertices_path,
            )
            continue

        pred = np.load(
            vertices_path
        ).astype(np.float64)

        if pred.shape != (6890, 3):
            raise RuntimeError(
                f"{participant} {view_code}: "
                f"unexpected vertices shape "
                f"{pred.shape}"
            )

        # --------------------------------------------
        # Measured-height calibration
        # exactly as in the single-image experiment.
        # --------------------------------------------

        predicted_height = float(
            np.ptp(pred[:, 1])
        )

        height_scale = (
            measured_height
            / predicted_height
        )

        pred_scaled = (
            pred * height_scale
        )

        scaled_height = float(
            np.ptp(pred_scaled[:, 1])
        )

        # Translation is not part of body-shape
        # accuracy, so compare both canonical models
        # at their centroids.
        pred_centered = (
            pred_scaled
            - pred_scaled.mean(axis=0)
        )

        # Same-topology SMPL:
        # vertex i corresponds directly to vertex i.
        surface_errors_mm = (
            np.linalg.norm(
                pred_centered
                - reference_centered,
                axis=1,
            )
            * 1000.0
        )

        surface = metric_stats(
            surface_errors_mm
        )

        landmark_errors = []
        core_errors = []
        distal_errors = []

        for name, idx in (
            SMPL_INDEX_LANDMARKS.items()
        ):
            error_mm = float(
                np.linalg.norm(
                    pred_centered[idx]
                    - reference_centered[idx]
                )
                * 1000.0
            )

            landmark_errors.append(
                error_mm
            )

            if any(
                word in name
                for word in DISTAL_WORDS
            ):
                distal_errors.append(
                    error_mm
                )
            else:
                core_errors.append(
                    error_mm
                )

        landmark = metric_stats(
            landmark_errors
        )

        core = metric_stats(
            core_errors
        )

        distal = metric_stats(
            distal_errors
        )

        fitting_error = read_fitting_error(
            view_dir
            / "fitting_metrics.json"
        )

        rows.append(
            {
                "participant": participant,
                "source_folder": view_dir.name,
                "view_code": view_code,
                "view": VIEW_LABELS[view_code],

                "sex": sex,
                "age": info["age"],
                "mass_kg": info["mass_kg"],
                "measured_height_m": measured_height,

                "predicted_height_m": predicted_height,
                "height_scale_factor": height_scale,
                "scaled_height_m": scaled_height,

                "reference_height_m": reference_height,
                "reference_scale": reference_scale,
                "reference_minus_measured_height_mm":
                    (
                        reference_height
                        - measured_height
                    )
                    * 1000.0,

                "surface_mean_mm": surface["mean"],
                "surface_median_mm": surface["median"],
                "surface_p95_mm": surface["p95"],
                "surface_max_mm": surface["max"],

                "landmark_mean_mm": landmark["mean"],
                "landmark_median_mm": landmark["median"],
                "landmark_p95_mm": landmark["p95"],
                "landmark_max_mm": landmark["max"],

                "core_landmark_mean_mm": core["mean"],
                "core_landmark_p95_mm": core["p95"],

                "distal_landmark_mean_mm": distal["mean"],
                "distal_landmark_p95_mm": distal["p95"],

                "mhr_to_smpl_fitting_error":
                    fitting_error,
            }
        )


df = pd.DataFrame(rows)

if len(df) != 42:
    raise RuntimeError(
        f"Expected 42 evaluations, got {len(df)}"
    )


df["view_code"] = pd.Categorical(
    df["view_code"],
    categories=VIEW_ORDER,
    ordered=True,
)

df = df.sort_values(
    ["participant", "view_code"]
).reset_index(drop=True)


# ---------------------------------------------------------
# Full 42-image table
# ---------------------------------------------------------

all_path = (
    OUT_DIR
    / "all_42_view_accuracy.csv"
)

df.to_csv(
    all_path,
    index=False,
)


# ---------------------------------------------------------
# Summary by view, averaged across the 6 participants
# ---------------------------------------------------------

SUMMARY_METRICS = [
    "surface_mean_mm",
    "surface_median_mm",
    "surface_p95_mm",
    "landmark_mean_mm",
    "landmark_p95_mm",
    "core_landmark_mean_mm",
    "distal_landmark_mean_mm",
    "predicted_height_m",
    "height_scale_factor",
    "mhr_to_smpl_fitting_error",
]


view_summary = (
    df.groupby(
        ["view_code", "view"],
        observed=True,
    )[SUMMARY_METRICS]
    .agg(["mean", "std"])
    .reset_index()
)

view_summary.columns = [
    "_".join(
        str(x)
        for x in col
        if str(x)
    ).rstrip("_")
    if isinstance(col, tuple)
    else col
    for col in view_summary.columns
]

view_path = (
    OUT_DIR
    / "view_summary.csv"
)

view_summary.to_csv(
    view_path,
    index=False,
)


# ---------------------------------------------------------
# Summary by participant over all 7 views
# ---------------------------------------------------------

participant_summary = (
    df.groupby(
        "participant"
    )[SUMMARY_METRICS]
    .agg(["mean", "std"])
    .reset_index()
)

participant_summary.columns = [
    "_".join(
        str(x)
        for x in col
        if str(x)
    ).rstrip("_")
    if isinstance(col, tuple)
    else col
    for col in participant_summary.columns
]

participant_path = (
    OUT_DIR
    / "participant_summary.csv"
)

participant_summary.to_csv(
    participant_path,
    index=False,
)


# ---------------------------------------------------------
# Easy-to-read surface error matrix
# ---------------------------------------------------------

pivot = df.pivot(
    index="participant",
    columns="view_code",
    values="surface_mean_mm",
)

pivot = pivot.reindex(
    columns=VIEW_ORDER
)

pivot_path = (
    OUT_DIR
    / "surface_mean_matrix.csv"
)

pivot.to_csv(
    pivot_path
)


# ---------------------------------------------------------
# Console results
# ---------------------------------------------------------

print("\n====================================")
print("42-VIEW BODY-SCAN ACCURACY")
print("====================================")

print(
    df[
        [
            "participant",
            "view_code",
            "view",
            "surface_mean_mm",
            "surface_p95_mm",
            "landmark_mean_mm",
            "core_landmark_mean_mm",
            "distal_landmark_mean_mm",
            "height_scale_factor",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)


print("\n====================================")
print("MEAN ACCURACY BY VIEW")
print("====================================")

display_cols = [
    "view_code",
    "view",
    "surface_mean_mm_mean",
    "surface_mean_mm_std",
    "surface_p95_mm_mean",
    "landmark_mean_mm_mean",
    "core_landmark_mean_mm_mean",
    "distal_landmark_mean_mm_mean",
]

print(
    view_summary[
        display_cols
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)


best = (
    view_summary.sort_values(
        "surface_mean_mm_mean"
    ).iloc[0]
)

print("\n====================================")
print("BEST SINGLE VIEW")
print("====================================")

print(
    f"{best['view_code']} "
    f"({best['view']})"
)

print(
    "Mean surface error:",
    f"{best['surface_mean_mm_mean']:.3f} mm"
)

print(
    "SD across participants:",
    f"{best['surface_mean_mm_std']:.3f} mm"
)


print("\nSaved:")
print(all_path)
print(view_path)
print(participant_path)
print(pivot_path)
