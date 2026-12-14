from pathlib import Path
import sys
import numpy as np
import torch
import smplx

HOME = Path.home()
ROOT = HOME / "sipp-webapp"
OLD = HOME / "hiwi" / "mrigait_empkins"

sys.path.insert(0, str(OLD / "SMPL-Fitting"))
from landmarks import SMPL_INDEX_LANDMARKS

PARTICIPANTS = {
    "P01": ("F", 1.67),
    "P02": ("M", 1.77),
    "P03": ("F", 1.65),
    "P04": ("M", 1.77),
    "P05": ("M", 1.79),
    "P06": ("F", 1.47),
}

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


def model_path(sex):
    f = (
        "SMPL_FEMALE_chumpyfree.pkl"
        if sex == "F"
        else "SMPL_MALE_chumpyfree.pkl"
    )
    return ROOT / "reference/SMPL-Fitting/data/body_models/smpl" / f


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

models = {
    s: smplx.SMPL(model_path=str(model_path(s))).to(device)
    for s in ["F", "M"]
}


def get_ref(participant, sex):
    path = (
        OLD / "results" / participant /
        "bodyhull/smpl_fit/body/loose/"
        "bodyscan_ignored_segments.npz"
    )

    d = np.load(path, allow_pickle=True)

    betas = torch.tensor(
        d["shape"],
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        out = models[sex](
            betas=betas,
            body_pose=torch.zeros(1,69,device=device),
            global_orient=torch.zeros(1,3,device=device),
            transl=torch.zeros(1,3,device=device),
        )

    return out.vertices[0].cpu().numpy() * float(d["scale"])


for participant, (sex, height) in PARTICIPANTS.items():

    root = Path("eval_smpl_outputs") / participant

    front = next(
        d for d in root.iterdir()
        if d.is_dir() and d.name.endswith("0001")
    )

    pred = np.load(front / "canonical_smpl_vertices.npy")

    predicted_height = pred[:,1].max() - pred[:,1].min()
    pred *= height / predicted_height

    ref = get_ref(participant, sex)

    pred -= pred.mean(axis=0)
    ref -= ref.mean(axis=0)

    core = []
    distal = []

    for name, idx in SMPL_INDEX_LANDMARKS.items():

        err = np.linalg.norm(
            pred[idx] - ref[idx]
        ) * 1000.0

        if any(w in name for w in DISTAL_WORDS):
            distal.append(err)
        else:
            core.append(err)

    print(
        f"{participant}: "
        f"core={np.mean(core):6.2f} mm  "
        f"distal={np.mean(distal):6.2f} mm  "
        f"core_p95={np.percentile(core,95):6.2f} mm"
    )
