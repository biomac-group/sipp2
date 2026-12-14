from pathlib import Path
import sys
import numpy as np
import torch
import smplx

HOME = Path.home()
ROOT = HOME / "sipp-webapp"

OLD_PROJECT = HOME / "hiwi" / "mrigait_empkins"

sys.path.insert(
    0,
    str(OLD_PROJECT / "SMPL-Fitting"),
)

from landmarks import SMPL_INDEX_LANDMARKS


PARTICIPANTS = {
    "P01": "F",
    "P02": "M",
    "P03": "F",
    "P04": "M",
    "P05": "M",
    "P06": "F",
}


def model_path(sex):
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


def make_smpl(model, betas, device):

    betas = torch.tensor(
        betas,
        dtype=torch.float32,
        device=device,
    ).reshape(1, 10)

    with torch.no_grad():
        out = model(
            betas=betas,
            body_pose=torch.zeros(
                (1, 69),
                device=device,
            ),
            global_orient=torch.zeros(
                (1, 3),
                device=device,
            ),
            transl=torch.zeros(
                (1, 3),
                device=device,
            ),
        )

    return (
        out.vertices[0]
        .detach()
        .cpu()
        .numpy()
    )


def error_mm(a, b):
    d = np.linalg.norm(a - b, axis=1) * 1000.0

    return (
        np.mean(d),
        np.percentile(d, 95),
    )


def optimal_scale(pred, ref):
    # Remove translation before estimating scale
    p = pred - pred.mean(axis=0)
    r = ref - ref.mean(axis=0)

    s = np.sum(p * r) / np.sum(p * p)

    return float(s)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

models = {
    sex: smplx.SMPL(
        model_path=str(model_path(sex))
    ).to(device)
    for sex in ["F", "M"]
}

lm_ids = np.array(
    list(SMPL_INDEX_LANDMARKS.values()),
    dtype=int,
)


for participant, sex in PARTICIPANTS.items():

    pred_root = (
        Path("eval_smpl_outputs")
        / participant
    )

    front = next(
        x for x in pred_root.iterdir()
        if x.is_dir()
        and x.name.endswith("0001")
    )

    pred = np.load(
        front / "canonical_smpl_vertices.npy"
    )

    ref_file = (
        OLD_PROJECT
        / "results"
        / participant
        / "bodyhull"
        / "smpl_fit"
        / "body"
        / "loose"
        / "bodyscan_ignored_segments.npz"
    )

    ref_data = np.load(
        ref_file,
        allow_pickle=True,
    )

    ref_shape = ref_data["shape"]
    stored_scale = float(ref_data["scale"])

    # Canonical reference WITHOUT scale
    ref_unscaled = make_smpl(
        models[sex],
        ref_shape,
        device,
    )

    # Existing comparison
    ref_scaled = ref_unscaled * stored_scale

    raw_mean, raw_p95 = error_mm(
        pred,
        ref_scaled,
    )

    # Diagnostic: ignore Markus scale
    noscale_mean, noscale_p95 = error_mm(
        pred,
        ref_unscaled,
    )

    # Diagnostic: find optimal global scale for prediction
    s = optimal_scale(
        pred,
        ref_scaled,
    )

    pred_center = pred - pred.mean(axis=0)
    ref_center = ref_scaled - ref_scaled.mean(axis=0)

    pred_opt = pred_center * s

    opt_mean, opt_p95 = error_mm(
        pred_opt,
        ref_center,
    )

    lm_mean, lm_p95 = error_mm(
        pred_opt[lm_ids],
        ref_center[lm_ids],
    )

    print("\n==============================")
    print(participant)
    print("==============================")

    print(
        f"Stored reference scale : {stored_scale:.5f}"
    )

    print(
        f"Optimal prediction scale: {s:.5f}"
    )

    print(
        f"RAW surface            : "
        f"{raw_mean:.2f} mm "
        f"(p95 {raw_p95:.2f})"
    )

    print(
        f"NO reference scale     : "
        f"{noscale_mean:.2f} mm "
        f"(p95 {noscale_p95:.2f})"
    )

    print(
        f"OPTIMAL scale surface  : "
        f"{opt_mean:.2f} mm "
        f"(p95 {opt_p95:.2f})"
    )

    print(
        f"OPTIMAL scale landmarks: "
        f"{lm_mean:.2f} mm "
        f"(p95 {lm_p95:.2f})"
    )
