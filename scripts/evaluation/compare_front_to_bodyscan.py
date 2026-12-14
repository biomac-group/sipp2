from pathlib import Path
import sys
import json

import numpy as np
import torch
import smplx

HOME = Path.home()
ROOT = HOME / "sipp-webapp"

REFERENCE_ROOT = ROOT / "reference"

OLD_PROJECT = (
    HOME
    / "hiwi"
    / "mrigait_empkins"
)

sys.path.insert(
    0,
    str(OLD_PROJECT / "SMPL-Fitting"),
)

from landmarks import SMPL_INDEX_LANDMARKS


PARTICIPANTS = {
    "P01": ("F", 72.4),
    "P02": ("M", 72.2),
    "P03": ("F", 64.0),
    "P04": ("M", 88.5),
    "P05": ("M", 86.5),
    "P06": ("F", 44.0),
}


def model_path(sex):
    name = (
        "SMPL_FEMALE_chumpyfree.pkl"
        if sex == "F"
        else "SMPL_MALE_chumpyfree.pkl"
    )

    return (
        REFERENCE_ROOT
        / "SMPL-Fitting"
        / "data"
        / "body_models"
        / "smpl"
        / name
    )


def make_canonical_reference(
    smpl_model,
    betas,
    scale,
    device,
):
    betas = torch.tensor(
        betas,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        result = smpl_model(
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
        result.vertices[0]
        .detach()
        .cpu()
        .numpy()
    )

    # SMPL-Fitting stores an additional global scale.
    return vertices * float(scale)


def metrics(pred, ref):
    distances = (
        np.linalg.norm(pred - ref, axis=1)
        * 1000.0
    )

    return {
        "mean_mm": float(np.mean(distances)),
        "median_mm": float(np.median(distances)),
        "p95_mm": float(np.percentile(distances, 95)),
        "max_mm": float(np.max(distances)),
    }


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    models = {}

    for sex in ["F", "M"]:
        models[sex] = smplx.SMPL(
            model_path=str(model_path(sex)),
        ).to(device)

    all_results = []

    for participant, (sex, mass) in PARTICIPANTS.items():

        # ----------------------------------------------------
        # Find front-view prediction: image xxxx0001
        # ----------------------------------------------------

        pred_root = (
            Path("eval_smpl_outputs")
            / participant
        )

        front_dirs = sorted(
            d for d in pred_root.iterdir()
            if d.is_dir()
            and d.name.endswith("0001")
        )

        if len(front_dirs) != 1:
            raise RuntimeError(
                f"{participant}: expected exactly one 0001 view, "
                f"found {front_dirs}"
            )

        front_dir = front_dirs[0]

        pred_vertices = np.load(
            front_dir
            / "canonical_smpl_vertices.npy"
        )

        pred_npz = np.load(
            front_dir
            / "fitted_smpl.npz"
        )

        pred_betas = np.asarray(
            pred_npz["betas"]
        ).reshape(1, 10)

        # ----------------------------------------------------
        # Reference: Markus's loose bodyscan SMPL fit
        # ----------------------------------------------------

        reference_file = (
            OLD_PROJECT
            / "results"
            / participant
            / "bodyhull"
            / "smpl_fit"
            / "body"
            / "loose"
            / "bodyscan_ignored_segments.npz"
        )

        ref = np.load(
            reference_file,
            allow_pickle=True,
        )

        ref_betas = np.asarray(
            ref["shape"]
        ).reshape(1, 10)

        ref_scale = float(
            np.asarray(ref["scale"])
        )

        ref_vertices = make_canonical_reference(
            models[sex],
            ref_betas,
            ref_scale,
            device,
        )

        # ----------------------------------------------------
        # Full surface error
        # ----------------------------------------------------

        surface = metrics(
            pred_vertices,
            ref_vertices,
        )

        # ----------------------------------------------------
        # Anatomical landmark error
        # ----------------------------------------------------

        landmark_indices = np.array(
            list(SMPL_INDEX_LANDMARKS.values()),
            dtype=int,
        )

        landmark_pred = pred_vertices[
            landmark_indices
        ]

        landmark_ref = ref_vertices[
            landmark_indices
        ]

        landmark = metrics(
            landmark_pred,
            landmark_ref,
        )

        beta_l2 = float(
            np.linalg.norm(
                pred_betas - ref_betas
            )
        )

        pred_extent = (
            pred_vertices.max(axis=0)
            - pred_vertices.min(axis=0)
        ) * 1000.0

        ref_extent = (
            ref_vertices.max(axis=0)
            - ref_vertices.min(axis=0)
        ) * 1000.0

        result = {
            "participant": participant,
            "sex": sex,
            "mass_kg": mass,
            "view": front_dir.name,
            "reference_scale": ref_scale,
            "beta_l2": beta_l2,

            "surface_mean_mm":
                surface["mean_mm"],
            "surface_median_mm":
                surface["median_mm"],
            "surface_p95_mm":
                surface["p95_mm"],
            "surface_max_mm":
                surface["max_mm"],

            "landmark_mean_mm":
                landmark["mean_mm"],
            "landmark_median_mm":
                landmark["median_mm"],
            "landmark_p95_mm":
                landmark["p95_mm"],
            "landmark_max_mm":
                landmark["max_mm"],

            "pred_extent_mm":
                pred_extent.tolist(),
            "reference_extent_mm":
                ref_extent.tolist(),
        }

        all_results.append(result)

        print("\n==============================")
        print(participant, "-", front_dir.name)
        print("==============================")

        print(
            "Reference scale:",
            round(ref_scale, 5),
        )

        print(
            "Surface mean:",
            f"{surface['mean_mm']:.2f} mm"
        )

        print(
            "Surface p95 :",
            f"{surface['p95_mm']:.2f} mm"
        )

        print(
            "Landmark mean:",
            f"{landmark['mean_mm']:.2f} mm"
        )

        print(
            "Landmark p95 :",
            f"{landmark['p95_mm']:.2f} mm"
        )

        print(
            "Beta L2:",
            f"{beta_l2:.3f}"
        )

        print(
            "Pred extent:",
            np.round(pred_extent, 1)
        )

        print(
            "Ref extent :",
            np.round(ref_extent, 1)
        )

    out = (
        Path("eval_smpl_outputs")
        / "front_vs_bodyscan.json"
    )

    with out.open("w") as f:
        json.dump(
            all_results,
            f,
            indent=2,
        )

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
