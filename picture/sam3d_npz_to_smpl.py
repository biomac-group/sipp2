import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# MHR is cloned into the picture image (see Dockerfile); the SMPL models come
# from reference/SMPL-Fitting/data/body_models/smpl, mounted at SMPL_DIR.
MHR_ROOT = Path(os.environ.get("MHR_ROOT", "/opt/MHR"))
MHR_ASSETS = MHR_ROOT / "assets"
CONVERTER_DIR = MHR_ROOT / "tools" / "mhr_smpl_conversion"
SMPL_DIR = Path(os.environ.get("SMPL_DIR", "/smpl"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(CONVERTER_DIR))

from mhr.mhr import MHR
from conversion import Conversion
from smpl_loading import build_smpl, find_smpl_model


def step(frac: float, text: str) -> None:
    """Progress marker; picture/service.py forwards it to the job timeline."""
    print(f"SIPP_STEP|{frac:.2f}|{text}", flush=True)


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--gender",
        required=True,
        choices=["female", "male"],
    )
    parser.add_argument("--mesh", default=None)
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    smpl_path = find_smpl_model(SMPL_DIR, args.gender)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Loading:", input_path)

    data = np.load(input_path)

    sam3d_output = {
        key: np.asarray(data[key])
        for key in data.files
    }

    # conversion.py uses ./assets/... internally.
    # Make it independent of caller working directory.
    original_cwd = Path.cwd()
    os.chdir(CONVERTER_DIR)

    try:
        step(0.65, "Loading the MHR and SMPL body models")
        print("Loading MHR...")
        mhr_model = MHR.from_files(
            folder=MHR_ASSETS,
            lod=1,
            device=device,
        )

        print("Loading SMPL:", args.gender)
        print("SMPL file:", smpl_path)
        smpl_model = build_smpl(SMPL_DIR, args.gender).to(device)

        converter = Conversion(
            mhr_model=mhr_model,
            smpl_model=smpl_model,
            method="pytorch",
            batch_size=1,
        )

        step(0.75, "Fitting SMPL to the reconstructed MHR body")
        print("Running MHR -> SMPL...")

        results = converter.convert_sam3d_output_to_smpl(
            sam3d_outputs=[sam3d_output],
            return_smpl_meshes=True,
            return_smpl_parameters=True,
            return_smpl_vertices=True,
            return_fitting_errors=True,
            batch_size=1,
        )

    finally:
        os.chdir(original_cwd)

    params = results.result_parameters

    if not isinstance(params, dict):
        raise RuntimeError(
            f"Unexpected SMPL parameters: {type(params)}"
        )

    clean = {
        key: to_numpy(value)
        for key, value in params.items()
    }

    required = [
        "betas",
        "body_pose",
        "global_orient",
        "transl",
    ]

    missing = [k for k in required if k not in clean]

    if missing:
        raise RuntimeError(
            f"Missing SMPL parameters: {missing}"
        )

    step(0.90, "Computing the upright body surface and canonical height")

    # Body surface for the SOMA, no-tissue and direct-scaling routes, which
    # read 'vertices' (6890 x 3, metres, Y up). The fitted global_orient and
    # transl place the body in the SAM3D camera frame (upside down, metres in
    # front of the camera), so they are left out: the body keeps the posture
    # from the photo, upright at the origin. The parameters are saved as
    # fitted; HIT reads those.
    with torch.no_grad():
        upright_output = smpl_model(
            betas=torch.as_tensor(clean["betas"], dtype=torch.float32, device=device).reshape(1, -1)[:, :10],
            body_pose=torch.as_tensor(clean["body_pose"], dtype=torch.float32, device=device).reshape(1, 69),
            global_orient=torch.zeros((1, 3), dtype=torch.float32, device=device),
            transl=torch.zeros((1, 3), dtype=torch.float32, device=device),
        )
    upright_vertices = upright_output.vertices[0].detach().cpu().numpy().astype(np.float64)

    np.savez_compressed(
        output_path,
        betas=clean["betas"],
        body_pose=clean["body_pose"],
        global_orient=clean["global_orient"],
        transl=clean["transl"],
        vertices=upright_vertices,
    )

    print("Saved SMPL:", output_path)

    for key in required:
        print(key, clean[key].shape)

    # --------------------------------------------------
    # Canonical SMPL height
    # --------------------------------------------------
    #
    # Do NOT measure height from the posed reconstruction.
    # Generate the same fitted SMPL identity using:
    #   - fitted betas
    #   - zero body pose
    #   - zero global orientation
    #   - zero translation
    #
    # SMPL uses metres, and the vertical axis is Y.
    #
    betas_tensor = torch.as_tensor(
        clean["betas"],
        dtype=torch.float32,
        device=device,
    ).reshape(1, 10)

    with torch.no_grad():
        canonical_output = smpl_model(
            betas=betas_tensor,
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

    canonical_vertices = (
        canonical_output.vertices[0]
        .detach()
        .cpu()
        .numpy()
    )

    canonical_height_m = float(
        canonical_vertices[:, 1].max()
        - canonical_vertices[:, 1].min()
    )

    print(
        "Canonical SMPL height:",
        f"{canonical_height_m:.6f} m",
    )

    if args.mesh and results.result_meshes:
        mesh_path = Path(args.mesh).resolve()
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        results.result_meshes[0].export(mesh_path)
        print("Saved mesh:", mesh_path)

    errors = to_numpy(results.result_errors)

    print("Fitting error:", errors)

    if args.metrics:
        metrics_path = Path(args.metrics).resolve()
        metrics_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with metrics_path.open("w") as f:
            json.dump(
                {
                    "device": str(device),
                    "gender": args.gender,
                    "fitting_error": errors.tolist(),
                    "canonical_height_m": canonical_height_m,
                },
                f,
                indent=2,
            )

        print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
