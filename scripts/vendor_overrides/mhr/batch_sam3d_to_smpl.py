import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import smplx
import trimesh

MHR_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_DIR = Path(__file__).resolve().parent
REFERENCE_ROOT = MHR_ROOT.parent

sys.path.insert(0, str(MHR_ROOT))
sys.path.insert(0, str(CONVERTER_DIR))

from mhr.mhr import MHR
from conversion import Conversion


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def load_metadata(path):
    result = {}

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            result[row["participant"]] = {
                "sex": row["sex"].strip().upper(),
                "mass": float(row["mass"]),
            }

    return result


def make_canonical_vertices(smpl_model, betas, device):
    betas_t = torch.as_tensor(
        betas,
        dtype=torch.float32,
        device=device,
    )

    batch_size = betas_t.shape[0]

    with torch.no_grad():
        result = smpl_model(
            betas=betas_t,
            body_pose=torch.zeros(
                (batch_size, 69),
                dtype=torch.float32,
                device=device,
            ),
            global_orient=torch.zeros(
                (batch_size, 3),
                dtype=torch.float32,
                device=device,
            ),
            transl=torch.zeros(
                (batch_size, 3),
                dtype=torch.float32,
                device=device,
            ),
        )

    return result.vertices.detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--metadata", required=True)

    args = parser.parse_args()

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    metadata_path = Path(args.metadata).resolve()

    output_root.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(metadata_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    female_path = (
        REFERENCE_ROOT
        / "SMPL-Fitting"
        / "data"
        / "body_models"
        / "smpl"
        / "SMPL_FEMALE_chumpyfree.pkl"
    )

    male_path = (
        REFERENCE_ROOT
        / "SMPL-Fitting"
        / "data"
        / "body_models"
        / "smpl"
        / "SMPL_MALE_chumpyfree.pkl"
    )

    print("\nLoading MHR once...")
    init_start = time.perf_counter()

    # conversion.py expects its asset paths relative to this directory.
    original_cwd = Path.cwd()
    os.chdir(CONVERTER_DIR)

    try:
        mhr_model = MHR.from_files(
            lod=1,
            device=device,
        )

        print("Loading female SMPL...")
        female_smpl = smplx.SMPL(
            model_path=str(female_path),
        ).to(device)

        print("Loading male SMPL...")
        male_smpl = smplx.SMPL(
            model_path=str(male_path),
        ).to(device)

        converters = {
            "F": Conversion(
                mhr_model=mhr_model,
                smpl_model=female_smpl,
                method="pytorch",
                batch_size=1,
            ),
            "M": Conversion(
                mhr_model=mhr_model,
                smpl_model=male_smpl,
                method="pytorch",
                batch_size=1,
            ),
        }

        models = {
            "F": female_smpl,
            "M": male_smpl,
        }

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        init_seconds = time.perf_counter() - init_start

        print(
            f"Initialization complete: {init_seconds:.2f} sec"
        )

        rows = []

        participant_dirs = sorted(
            p for p in input_root.iterdir()
            if p.is_dir() and p.name.startswith("P")
        )

        for participant_dir in participant_dirs:
            participant = participant_dir.name

            if participant not in metadata:
                raise RuntimeError(
                    f"No metadata for {participant}"
                )

            sex = metadata[participant]["sex"]
            mass = metadata[participant]["mass"]

            converter = converters[sex]
            smpl_model = models[sex]

            print(
                f"\n=== {participant} | "
                f"sex={sex} | mass={mass} kg ==="
            )

            view_dirs = sorted(
                p for p in participant_dir.iterdir()
                if p.is_dir()
            )

            for view_dir in view_dirs:
                sam_file = view_dir / "sam3d_output.npz"

                if not sam_file.exists():
                    continue

                view = view_dir.name

                result_dir = output_root / participant / view
                result_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                print(f"\n{participant} / {view}")

                data = np.load(sam_file)

                sam_output = {
                    key: np.asarray(data[key])
                    for key in data.files
                }

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                start = time.perf_counter()

                results = converter.convert_sam3d_output_to_smpl(
                    sam3d_outputs=[sam_output],
                    return_smpl_meshes=True,
                    return_smpl_parameters=True,
                    return_smpl_vertices=True,
                    return_fitting_errors=True,
                    batch_size=1,
                )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                elapsed = time.perf_counter() - start

                params = results.result_parameters

                if not isinstance(params, dict):
                    raise RuntimeError(
                        "Unexpected parameter result type"
                    )

                clean = {
                    key: to_numpy(value)
                    for key, value in params.items()
                }

                required = {
                    "betas",
                    "body_pose",
                    "global_orient",
                    "transl",
                }

                missing = required - set(clean)

                if missing:
                    raise RuntimeError(
                        f"{participant}/{view}: "
                        f"missing {sorted(missing)}"
                    )

                # Preserve all 69 SMPL body-pose values.
                np.savez_compressed(
                    result_dir / "fitted_smpl.npz",
                    betas=clean["betas"],
                    body_pose=clean["body_pose"],
                    global_orient=clean["global_orient"],
                    transl=clean["transl"],
                )

                # Save fitted/posed SMPL mesh.
                if results.result_meshes:
                    results.result_meshes[0].export(
                        result_dir / "fitted_smpl.obj"
                    )

                # ------------------------------------------------
                # Canonical SMPL body:
                # same betas but zero pose/orientation/translation.
                # This is what we will use for cross-view
                # BODY-SHAPE comparison.
                # ------------------------------------------------

                canonical_vertices = make_canonical_vertices(
                    smpl_model,
                    clean["betas"],
                    device,
                )[0]

                np.save(
                    result_dir / "canonical_smpl_vertices.npy",
                    canonical_vertices,
                )

                canonical_mesh = trimesh.Trimesh(
                    vertices=canonical_vertices,
                    faces=smpl_model.faces,
                    process=False,
                )

                canonical_mesh.export(
                    result_dir / "canonical_smpl.obj"
                )

                errors = to_numpy(
                    results.result_errors
                ).reshape(-1)

                fitting_error = (
                    float(errors[0])
                    if len(errors)
                    else float("nan")
                )

                metrics = {
                    "participant": participant,
                    "view": view,
                    "sex": sex,
                    "mass_kg": mass,
                    "device": str(device),
                    "conversion_seconds": elapsed,
                    "fitting_error": fitting_error,
                }

                with (
                    result_dir
                    / "fitting_metrics.json"
                ).open("w") as f:
                    json.dump(
                        metrics,
                        f,
                        indent=2,
                    )

                print(
                    f"  fitting error: {fitting_error:.6f}"
                )
                print(
                    f"  conversion: {elapsed:.3f} sec"
                )

                rows.append(metrics)

        report = output_root / "mhr_smpl_timings.csv"

        with report.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "participant",
                    "view",
                    "sex",
                    "mass_kg",
                    "device",
                    "conversion_seconds",
                    "fitting_error",
                ],
            )

            writer.writeheader()
            writer.writerows(rows)

        print("\n===================================")
        print("MHR -> SMPL batch completed")
        print("Conversions:", len(rows))
        print("Report:", report)
        print("===================================")

    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
