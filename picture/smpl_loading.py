"""Load the official SMPL pickles without installing chumpy.

The SMPL v1.1.0 ``.pkl`` files store ``shapedirs`` as a ``chumpy.Ch`` object.
Everything else is plain NumPy/SciPy. This unpickler replaces the chumpy class
with a stub and keeps the array it wraps, so smplx can use the model directly.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class _ChumpyStub:
    def __init__(self, *args, **kwargs):
        self.state = None

    def __setstate__(self, state):
        self.state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return _ChumpyStub
        return super().find_class(module, name)


def load_smpl_data(path: Path) -> dict:
    with Path(path).open("rb") as f:
        data = _Unpickler(f, encoding="latin1").load()

    for key, value in list(data.items()):
        if isinstance(value, _ChumpyStub):
            state = value.state
            if not isinstance(state, dict) or "x" not in state:
                raise ValueError(f"{path}: cannot read chumpy field {key!r}")
            data[key] = np.asarray(state["x"])

    return data


def find_smpl_model(smpl_dir: Path, gender: str) -> Path:
    gender_upper = gender.upper()
    for name in (f"SMPL_{gender_upper}_chumpyfree.pkl", f"SMPL_{gender_upper}.pkl"):
        candidate = Path(smpl_dir) / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No SMPL {gender} model in {smpl_dir}. "
        "Run 'python3 scripts/setup.py' on the host."
    )


def build_smpl(smpl_dir: Path, gender: str):
    """Return an ``smplx.SMPL`` model for ``gender`` ('female' or 'male')."""
    import smplx
    from smplx.utils import Struct

    path = find_smpl_model(smpl_dir, gender)
    data = load_smpl_data(path)
    return smplx.SMPL(model_path=str(path), data_struct=Struct(**data))
