from pathlib import Path
from itertools import combinations
import csv
import json

import numpy as np


ROOT = Path("eval_smpl_outputs")
OUT = ROOT / "cross_view_analysis"
OUT.mkdir(parents=True, exist_ok=True)


def load_view(view_dir):
    smpl = np.load(view_dir / "fitted_smpl.npz")
    verts = np.load(view_dir / "canonical_smpl_vertices.npy")

    with open(view_dir / "fitting_metrics.json") as f:
        metrics = json.load(f)

    return {
        "betas": np.asarray(smpl["betas"]).reshape(-1),
        "verts": np.asarray(verts),
        "fitting_error": float(metrics["fitting_error"]),
    }


pairwise_rows = []
reference_rows = []
summary_rows = []


for participant_dir in sorted(ROOT.glob("P*")):
    if not participant_dir.is_dir():
        continue

    participant = participant_dir.name

    view_dirs = sorted(
        d for d in participant_dir.iterdir()
        if d.is_dir()
        and (d / "fitted_smpl.npz").exists()
        and (d / "canonical_smpl_vertices.npy").exists()
    )

    views = {
        d.name: load_view(d)
        for d in view_dirs
    }

    names = sorted(views)

    if not names:
        continue

    print(f"\n=== {participant} ===")

    # --------------------------------------------------------
    # Compare every view with view 0001.
    # Markus's first selected image acts as a common reference.
    # --------------------------------------------------------

    reference_name = next(
        (name for name in names if name.endswith("0001")),
        names[0],
    )

    ref = views[reference_name]

    for name in names:
        cur = views[name]

        distances_mm = (
            np.linalg.norm(
                cur["verts"] - ref["verts"],
                axis=1,
            )
            * 1000.0
        )

        beta_diff = cur["betas"] - ref["betas"]

        row = {
            "participant": participant,
            "reference_view": reference_name,
            "view": name,
            "beta_l2": float(np.linalg.norm(beta_diff)),
            "surface_mean_mm": float(np.mean(distances_mm)),
            "surface_median_mm": float(np.median(distances_mm)),
            "surface_p95_mm": float(np.percentile(distances_mm, 95)),
            "surface_max_mm": float(np.max(distances_mm)),
            "fitting_error": cur["fitting_error"],
        }

        reference_rows.append(row)

        print(
            f"{name}: "
            f"mean={row['surface_mean_mm']:.2f} mm, "
            f"p95={row['surface_p95_mm']:.2f} mm, "
            f"beta_L2={row['beta_l2']:.3f}, "
            f"fit={row['fitting_error']:.6f}"
        )

    # --------------------------------------------------------
    # All 21 pairwise comparisons for seven views.
    # This avoids judging everything only relative to 0001.
    # --------------------------------------------------------

    participant_pairwise_means = []
    participant_pairwise_p95 = []
    participant_beta_l2 = []

    for a, b in combinations(names, 2):
        va = views[a]
        vb = views[b]

        distances_mm = (
            np.linalg.norm(
                va["verts"] - vb["verts"],
                axis=1,
            )
            * 1000.0
        )

        beta_l2 = float(
            np.linalg.norm(
                va["betas"] - vb["betas"]
            )
        )

        row = {
            "participant": participant,
            "view_a": a,
            "view_b": b,
            "beta_l2": beta_l2,
            "surface_mean_mm": float(np.mean(distances_mm)),
            "surface_median_mm": float(np.median(distances_mm)),
            "surface_p95_mm": float(np.percentile(distances_mm, 95)),
            "surface_max_mm": float(np.max(distances_mm)),
        }

        pairwise_rows.append(row)

        participant_pairwise_means.append(
            row["surface_mean_mm"]
        )
        participant_pairwise_p95.append(
            row["surface_p95_mm"]
        )
        participant_beta_l2.append(beta_l2)

    # --------------------------------------------------------
    # Canonical body dimension variability
    # --------------------------------------------------------

    extents = np.array([
        views[name]["verts"].max(axis=0)
        - views[name]["verts"].min(axis=0)
        for name in names
    ]) * 1000.0

    fitting_errors = np.array([
        views[name]["fitting_error"]
        for name in names
    ])

    summary_rows.append({
        "participant": participant,
        "views": len(names),

        "pairwise_surface_mean_mm":
            float(np.mean(participant_pairwise_means)),

        "pairwise_surface_mean_max_mm":
            float(np.max(participant_pairwise_means)),

        "pairwise_surface_p95_mean_mm":
            float(np.mean(participant_pairwise_p95)),

        "pairwise_beta_l2_mean":
            float(np.mean(participant_beta_l2)),

        "extent_x_mean_mm":
            float(np.mean(extents[:, 0])),
        "extent_x_std_mm":
            float(np.std(extents[:, 0])),

        "extent_y_mean_mm":
            float(np.mean(extents[:, 1])),
        "extent_y_std_mm":
            float(np.std(extents[:, 1])),

        "extent_z_mean_mm":
            float(np.mean(extents[:, 2])),
        "extent_z_std_mm":
            float(np.std(extents[:, 2])),

        "fitting_error_mean":
            float(np.mean(fitting_errors)),
        "fitting_error_std":
            float(np.std(fitting_errors)),
    })


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


write_csv(
    OUT / "reference_view_comparison.csv",
    reference_rows,
)

write_csv(
    OUT / "all_pairwise_comparisons.csv",
    pairwise_rows,
)

write_csv(
    OUT / "participant_summary.csv",
    summary_rows,
)

print("\nSaved:")
print(OUT / "reference_view_comparison.csv")
print(OUT / "all_pairwise_comparisons.csv")
print(OUT / "participant_summary.csv")
