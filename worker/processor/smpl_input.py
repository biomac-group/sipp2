import pickle
from pathlib import Path
from typing import Any

import numpy as np


def _as_row(
    value: Any,
    name: str,
    minimum_width: int,
) -> np.ndarray:
    """Return a float32 SMPL parameter as one row."""

    array = np.asarray(
        value,
        dtype=np.float32,
    )

    if array.size == 0:
        raise ValueError(
            f"SMPL parameter '{name}' is empty."
        )

    array = array.reshape(1, -1)

    if array.shape[1] < minimum_width:
        raise ValueError(
            f"SMPL parameter '{name}' contains "
            f"{array.shape[1]} values; at least "
            f"{minimum_width} are required."
        )

    return array


def convert_npz_to_hit_pkl(
    npz_path: Path,
    pkl_path: Path,
) -> Path:
    """
    Convert an uploaded SMPL NPZ file into the
    dictionary expected by HIT.

    Supported formats:

    1. Body-hull / SMPL-Fitting:
       shape, pose, trans

    2. Already HIT-compatible:
       betas, global_orient, body_pose, transl
    """

    if not npz_path.exists():
        raise FileNotFoundError(
            f"SMPL NPZ input not found: {npz_path}"
        )

    with np.load(
        npz_path,
        allow_pickle=False,
    ) as data:
        keys = set(data.files)

        hit_keys = {
            "betas",
            "global_orient",
            "body_pose",
            "transl",
        }

        fitted_keys = {
            "shape",
            "pose",
            "trans",
        }

        if hit_keys.issubset(keys):
            betas = _as_row(
                data["betas"],
                "betas",
                10,
            )[:, :10]

            global_orient = _as_row(
                data["global_orient"],
                "global_orient",
                3,
            )[:, :3]

            body_pose = _as_row(
                data["body_pose"],
                "body_pose",
                63,
            )[:, :63]

            transl = _as_row(
                data["transl"],
                "transl",
                3,
            )[:, :3]

        elif fitted_keys.issubset(keys):
            shape = _as_row(
                data["shape"],
                "shape",
                10,
            )

            pose = _as_row(
                data["pose"],
                "pose",
                66,
            )

            trans = _as_row(
                data["trans"],
                "trans",
                3,
            )

            betas = shape[:, :10]
            global_orient = pose[:, :3]
            body_pose = pose[:, 3:66]
            transl = trans[:, :3]

        else:
            raise ValueError(
                "Unsupported SMPL NPZ structure. "
                "Expected either "
                "[shape, pose, trans] or "
                "[betas, global_orient, body_pose, transl]. "
                "Found keys: "
                + ", ".join(sorted(keys))
            )

    payload = {
        "betas": betas,
        "global_orient": global_orient,
        "body_pose": body_pose,
        "transl": transl,
    }

    pkl_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = pkl_path.with_suffix(
        ".pkl.tmp"
    )

    with temporary_path.open("wb") as file:
        pickle.dump(
            payload,
            file,
            protocol=4,
        )

    temporary_path.replace(pkl_path)

    return pkl_path


def ensure_hit_pkl(
    input_dir: Path,
) -> tuple[Path, str, bool]:
    """
    Return a HIT-compatible input_smpl.pkl.

    Returns:
        output path,
        original format,
        whether conversion was performed
    """

    pkl_path = input_dir / "input_smpl.pkl"
    npz_path = input_dir / "input_smpl.npz"

    if pkl_path.exists():
        return pkl_path, "pkl", False

    if npz_path.exists():
        converted_path = convert_npz_to_hit_pkl(
            npz_path,
            pkl_path,
        )

        return converted_path, "npz", True

    raise FileNotFoundError(
        "Missing SMPL input. Expected "
        "input_smpl.pkl or input_smpl.npz."
    )
