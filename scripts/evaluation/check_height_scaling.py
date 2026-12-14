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
    "P01": {"sex": "F", "height": 1.67},
    "P02": {"sex": "M", "height": 1.77},
    "P03": {"sex": "F", "height": 1.65},
    "P04": {"sex": "M", "height": 1.77},
    "P05": {"sex": "M", "height": 1.79},
    "P06": {"sex": "F", "height": 1.47},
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


def make_reference(model, betas, scale, device):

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

    verts = (
        out.vertices[0]
        .detach()
        .cpu()
        .numpy()
    )

    return verts * float(scale)


def get_errors(pred, ref):

    # remove any tiny origin difference
    pred = pred - pred.mean(axis=0)
    ref = ref - ref.mean(axis=0)

    d = np.linalg.norm(
        pred - ref,
        axis=1,
    ) * 1000.0

    return {
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
    }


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


for participant, info in PARTICIPANTS.items():

    sex = info["sex"]
    true_height = info["height"]

    pred_root = (
        Path("eval_smpl_outputs")
        / participant
    )

    front = next(
        d for d in pred_root.iterdir()
        if d.is_dir()
        and d.name.endswith("0001")
    )

    pred = np.load(
        front / "canonical_smpl_vertices.npy"
    )

    # SMPL canonical vertical axis = Y
    predicted_height = (
        pred[:, 1].max()
        - pred[:, 1].min()
    )

    height_scale = (
        true_height / predicted_height
    )

    # scale around body centre
    pred_center = pred.mean(axis=0)

    pred_scaled = (
        (pred - pred_center) * height_scale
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

    ref = make_reference(
        models[sex],
        ref_data["shape"],
        float(ref_data["scale"]),
        device,
    )

    ref = ref - ref.mean(axis=0)

    surface = get_errors(
        pred_scaled,
        ref,
    )

    landmark = get_errors(
        pred_scaled[lm_ids],
        ref[lm_ids],
    )

    scaled_height = (
        pred_scaled[:, 1].max()
        - pred_scaled[:, 1].min()
    )

    print("\n==============================")
    print(participant)
    print("==============================")

    print(
        f"Measured height       : "
        f"{true_height:.3f} m"
    )

    print(
        f"Predicted height      : "
        f"{predicted_height:.3f} m"
    )

    print(
        f"Height scale factor   : "
        f"{height_scale:.5f}"
    )

    print(
        f"Scaled model height   : "
        f"{scaled_height:.3f} m"
    )

    print(
        f"Surface mean          : "
        f"{surface['mean']:.2f} mm"
    )

    print(
        f"Surface p95           : "
        f"{surface['p95']:.2f} mm"
    )

    print(
        f"Landmark mean         : "
        f"{landmark['mean']:.2f} mm"
    )

    print(
        f"Landmark p95          : "
        f"{landmark['p95']:.2f} mm"
    )
