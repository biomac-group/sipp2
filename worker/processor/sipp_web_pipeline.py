import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh
import pandas as pd

from .soma_alignment import align_soma_to_participant


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------

JOBS_DIR = Path(os.getenv("JOBS_DIR", "/data/jobs")).resolve()
REFERENCE_DIR = Path(os.getenv("REFERENCE_DIR", "/data/reference")).resolve()
SIPP_REPO_DIR = Path(os.getenv("SIPP_REPO_DIR", str(REFERENCE_DIR))).resolve()

HIT_DIR = Path(os.getenv("HIT_DIR", str(REFERENCE_DIR / "HIT"))).resolve()
SKEL_DIR = Path(os.getenv("SKEL_DIR", str(REFERENCE_DIR / "SKEL"))).resolve()
SOMA_S1_DIR = Path(
    os.getenv("SOMA_S1_DIR", "/data/soma_s1")
).resolve()
SMPL_FITTING_DIR = Path(
    os.getenv(
        "SMPL_FITTING_DIR",
        str(REFERENCE_DIR / "SMPL-Fitting"),
    )
).resolve()

HIT_PYTHON = os.getenv("HIT_PYTHON", sys.executable)
SMPL_FITTING_PYTHON = os.getenv("SMPL_FITTING_PYTHON", sys.executable)
OPENSIM_PYTHON = os.getenv("OPENSIM_PYTHON", sys.executable)

BLENDER_EXECUTABLE = os.getenv("BLENDER_EXECUTABLE", "").strip()
BLENDER_SITE_DIR = os.getenv("BLENDER_SITE_DIR", "/app/blender_site").strip()

HIT_DEVICE = os.getenv("HIT_DEVICE", "cpu")
SKEL_DEVICE = os.getenv("SKEL_DEVICE", "cpu")
HIT_EXP_NAME_FEMALE = os.getenv("HIT_EXP_NAME_FEMALE", "hit_female")
HIT_EXP_NAME_MALE = os.getenv("HIT_EXP_NAME_MALE", "hit_male")

ALIGNMENT_MAX_CENTROID_M = float(
    os.getenv("ALIGNMENT_MAX_CENTROID_M", "0.05")
)
ALIGNMENT_MAX_MEAN_DISTANCE_M = float(
    os.getenv("ALIGNMENT_MAX_MEAN_DISTANCE_M", "0.03")
)
ALIGNMENT_MAX_P95_DISTANCE_M = float(
    os.getenv("ALIGNMENT_MAX_P95_DISTANCE_M", "0.06")
)
ALIGNMENT_MAX_EXTENT_RATIO_ERROR = float(
    os.getenv("ALIGNMENT_MAX_EXTENT_RATIO_ERROR", "0.15")
)
ALIGNMENT_MAX_PCA_ANGLE_DEG = float(
    os.getenv("ALIGNMENT_MAX_PCA_ANGLE_DEG", "15.0")
)

# These segments can be invalid in the raw BSIP result because their cut
# meshes may be empty or degenerate. They are replaced with values from the
# uploaded OpenSim model before the personalized model is written.
ALLOWED_RAW_BSIP_FALLBACK_SEGMENTS = {
    "hand_r",
    "hand_l",
    "toes_r",
    "toes_l",
}

# The web pipeline uses hull-derived arm BSIP values.
# Toes are kept from the uploaded OpenSim model through keep_bodies.
MODEL_DEFAULT_SEGMENTS = set()

REQUIRED_CORE_SEGMENTS = {
    "pelvis",
    "lumbar_body",
    "femur_r",
    "femur_l",
    "tibia_r",
    "tibia_l",
    "calcn_r",
    "calcn_l",
}

RAW_BSIP_COLUMNS = {
    "segment",
    "mass_kg",
    "com_x_m",
    "com_y_m",
    "com_z_m",
    "Ixx_kg_m2",
    "Iyy_kg_m2",
    "Izz_kg_m2",
    "Ixy_kg_m2",
    "Ixz_kg_m2",
    "Iyz_kg_m2",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def resolve_executable(value: str, label: str) -> str:
    """Resolve either an absolute executable path or a command on PATH."""
    value = str(value).strip()
    if not value:
        raise FileNotFoundError(f"{label} is not configured.")

    candidate = Path(value).expanduser()
    if candidate.is_file():
        return str(candidate.absolute())

    located = shutil.which(value)
    if located:
        return located

    raise FileNotFoundError(f"{label} not found: {value}")


def resolve_blender_executable() -> str:
    if BLENDER_EXECUTABLE:
        return resolve_executable(BLENDER_EXECUTABLE, "Blender executable")

    located = shutil.which("blender")
    if located:
        return located

    mac_blender = Path(
        "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    if mac_blender.is_file():
        return str(mac_blender)

    raise FileNotFoundError(
        "Blender was not found. Set BLENDER_EXECUTABLE to the Blender "
        "binary, for example "
        "/Applications/Blender.app/Contents/MacOS/Blender on macOS."
    )


def run_cmd(command: list[str], cwd: Path, log_file: Path) -> None:
    """
    Run an external research command without shell=True.

    Standard output and standard error are appended to the per-job command
    log so the UI can expose a useful failure report.
    """
    command = [str(part) for part in command]
    cwd = Path(cwd)
    log_file = Path(log_file)

    if not cwd.exists():
        raise FileNotFoundError(f"Command working directory not found: {cwd}")

    log_file.parent.mkdir(parents=True, exist_ok=True)

    with log_file.open("a", encoding="utf-8") as log:
        log.write("\n\n=== Running command ===\n")
        log.write(shlex.join(command) + "\n\n")
        log.flush()

        result = subprocess.run(
            command,
            cwd=str(cwd),
            stdout=log,
            stderr=log,
            check=False,
        )

        log.write(f"\n=== Exit code: {result.returncode} ===\n")

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: "
            f"{shlex.join(command)}. See {log_file}"
        )


# ---------------------------------------------------------------------------
# Per-job paths and logging
# ---------------------------------------------------------------------------


def prepare_job_paths(job_id: str) -> dict[str, Path]:
    """Create the isolated folder structure for one UI job."""
    current_job = JOBS_DIR / job_id

    paths = {
        "job": current_job,
        "inputs": current_job / "inputs",
        "outputs": current_job / "outputs",
        "work": current_job / "work",
        "bodyhull": current_job / "work" / "bodyhull",
        "smpl_fit": current_job / "work" / "bodyhull" / "smpl_fit",
        "hit_prediction": (
            current_job / "work" / "bodyhull" / "hit_prediction"
        ),
        "bsip": current_job / "work" / "bodyhull" / "bsip",
        "skel_refit": current_job / "work" / "skel_refit",
        "soma": current_job / "work" / "soma",
        "soma_aligned": current_job / "work" / "soma" / "aligned",
        "alignment": current_job / "work" / "alignment",
        "alignment_outputs": current_job / "outputs" / "alignment",
        "meshes_outputs": current_job / "outputs" / "meshes",
        "hit_meshes_outputs": (
            current_job / "outputs" / "meshes" / "hit"
        ),
        "smpl_surface": (
            current_job
            / "work"
            / "alignment"
            / "fitted_smpl_surface.obj"
        ),
        "skel_surface": (
            current_job
            / "work"
            / "alignment"
            / "refitted_skel_surface.obj"
        ),
        "alignment_scene": (
            current_job
            / "work"
            / "alignment"
            / "smpl_skel_alignment.glb"
        ),
        "alignment_report": (
            current_job
            / "work"
            / "alignment"
            / "alignment_report.json"
        ),
        "skel_refit_npz": (
            current_job
            / "work"
            / "skel_refit"
            / "refitted_skel.npz"
        ),
        "skel_refit_obj": (
            current_job
            / "work"
            / "skel_refit"
            / "refitted_skel_surface.obj"
        ),
        "bsip_pickle": (
            current_job
            / "work"
            / "bodyhull"
            / "bsip"
            / "HIT_body_loose_w_skel.pkl"
        ),
        "raw_bsip_csv": (
            current_job
            / "work"
            / "bodyhull"
            / "bsip"
            / "raw_bsip_values.csv"
        ),
        "raw_bsip_output_csv": (
            current_job / "outputs" / "raw_bsip_values.csv"
        ),
        "bsip_validation": (
            current_job / "outputs" / "bsip_validation.json"
        ),
        "personalized_bsip_csv": (
            current_job / "outputs" / "personalized_bsip.csv"
        ),
        "opensim_validation": (
            current_job / "outputs" / "opensim_validation.json"
        ),
        "log": current_job / "outputs" / "real_sipp_command.log",
    }

    directory_keys = {
        "job",
        "inputs",
        "outputs",
        "work",
        "bodyhull",
        "smpl_fit",
        "hit_prediction",
        "bsip",
        "skel_refit",
        "soma",
        "soma_aligned",
        "alignment",
        "alignment_outputs",
        "meshes_outputs",
        "hit_meshes_outputs",
    }
    for key in directory_keys:
        paths[key].mkdir(parents=True, exist_ok=True)

    return paths


def _json_safe(value):
    """Convert NumPy objects and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(data), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_json_log(output_dir: Path, data: dict) -> None:
    write_json(output_dir / "processing_log.json", data)


def find_file(root: Path, filename: str) -> Path | None:
    matches = sorted(Path(root).rglob(filename))
    return matches[0] if matches else None


def hit_exp_name(gender: str) -> str:
    return HIT_EXP_NAME_MALE if gender.lower() == "male" else HIT_EXP_NAME_FEMALE


# ---------------------------------------------------------------------------
# HIT and SMPL surface export
# ---------------------------------------------------------------------------


def run_hit(input_smpl: Path, paths: dict[str, Path], gender: str) -> Path:
    """Run HIT inference for the uploaded SMPL parameter file."""
    infer_script = HIT_DIR / "demos" / "infer_smpl.py"
    if not infer_script.exists():
        raise FileNotFoundError(f"HIT inference script not found: {infer_script}")

    hit_python = resolve_executable(HIT_PYTHON, "HIT Python")
    raw_hit_out = paths["work"] / "hit_raw"
    raw_hit_out.mkdir(parents=True, exist_ok=True)

    command = [
        hit_python,
        str(infer_script),
        f"--exp_name={hit_exp_name(gender)}",
        "--to_infer",
        "smpl_file",
        "--target_body",
        str(input_smpl),
        "--out_folder",
        str(raw_hit_out),
        "--device",
        HIT_DEVICE,
        "--ckpt_choice",
        "best",
        "--output",
        "meshes",
    ]
    run_cmd(command, cwd=HIT_DIR, log_file=paths["log"])
    return raw_hit_out


def scale_hit_outputs(
    raw_hit_out: Path,
    paths: dict[str, Path],
    scale_factor: float,
) -> Path:
    """
    Apply one uniform measured-height scale to the complete HIT result.

    The original HIT output is preserved. A scaled copy is created and used
    by the downstream SKEL -> BSIP -> OpenSim pipeline.

    The same scaling centre and factor are applied to:
      - smpl_mesh.obj
      - AT_mesh.obj
      - BT_mesh.obj
      - LT_mesh.obj
    """
    scale_factor = float(scale_factor)

    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError(
            f"Invalid HIT height scale factor: {scale_factor}"
        )

    if np.isclose(scale_factor, 1.0):
        return raw_hit_out

    required = [
        "smpl_mesh.obj",
        "AT_mesh.obj",
        "BT_mesh.obj",
        "LT_mesh.obj",
    ]

    for name in required:
        if find_file(raw_hit_out, name) is None:
            raise FileNotFoundError(
                f"Cannot height-scale HIT output; missing {name}"
            )

    scaled_root = paths["work"] / "hit_height_scaled"

    if scaled_root.exists():
        shutil.rmtree(scaled_root)

    shutil.copytree(raw_hit_out, scaled_root)

    scaled_smpl = find_file(
        scaled_root,
        "smpl_mesh.obj",
    )

    if scaled_smpl is None:
        raise FileNotFoundError(
            "Scaled HIT copy does not contain smpl_mesh.obj"
        )

    def read_vertices(obj_path: Path) -> np.ndarray:
        vertices = []

        with obj_path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file:
            for line in file:
                parts = line.strip().split()

                if (
                    len(parts) >= 4
                    and parts[0] == "v"
                ):
                    vertices.append(
                        [
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                        ]
                    )

        if not vertices:
            raise RuntimeError(
                f"No OBJ vertices found in {obj_path}"
            )

        return np.asarray(
            vertices,
            dtype=np.float64,
        )

    smpl_vertices = read_vertices(scaled_smpl)

    # Common centre for SMPL and all tissue meshes.
    # Using one centre preserves their relative alignment.
    centre = (
        smpl_vertices.min(axis=0)
        + smpl_vertices.max(axis=0)
    ) / 2.0

    def scale_obj(obj_path: Path) -> None:
        output_lines = []

        with obj_path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file:
            for line in file:
                parts = line.strip().split()

                if (
                    len(parts) >= 4
                    and parts[0] == "v"
                ):
                    xyz = np.asarray(
                        [
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                        ],
                        dtype=np.float64,
                    )

                    xyz = (
                        centre
                        + scale_factor * (xyz - centre)
                    )

                    extras = parts[4:]

                    new_line = (
                        f"v {xyz[0]:.9f} "
                        f"{xyz[1]:.9f} "
                        f"{xyz[2]:.9f}"
                    )

                    if extras:
                        new_line += " " + " ".join(extras)

                    output_lines.append(
                        new_line + "\n"
                    )
                else:
                    output_lines.append(line)

        obj_path.write_text(
            "".join(output_lines),
            encoding="utf-8",
        )

    for name in required:
        obj_path = find_file(
            scaled_root,
            name,
        )

        if obj_path is None:
            raise FileNotFoundError(name)

        scale_obj(obj_path)

    print(
        "Applied HIT height scale:",
        f"{scale_factor:.6f}",
        "centre:",
        centre.tolist(),
    )

    return scaled_root


def normalize_hit_outputs(
    raw_hit_out: Path,
    paths: dict[str, Path],
    gender: str,
) -> Path:
    """
    Copy HIT meshes into the exact ``estimate_bsip.py --model body`` layout.

    Expected layout:
      bodyhull/hit_prediction/body/hit_{gender}_best/
    """
    target_dir = (
        paths["hit_prediction"] / "body" / f"hit_{gender}_best"
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    required = ["AT_mesh.obj", "BT_mesh.obj", "LT_mesh.obj"]
    for name in required:
        source = find_file(raw_hit_out, name)
        if source is None:
            raise FileNotFoundError(
                f"HIT completed, but required mesh was not found: {name}"
            )
        shutil.copy2(source, target_dir / name)

    smpl_mesh = find_file(raw_hit_out, "smpl_mesh.obj")
    if smpl_mesh is None:
        raise FileNotFoundError(
            "HIT completed, but smpl_mesh.obj was not found."
        )
    shutil.copy2(smpl_mesh, target_dir / "smpl_mesh.obj")
    return target_dir



def export_smpl_surface_direct(
    input_smpl_npz: Path,
    paths: dict[str, Path],
    scale_factor: float = 1.0,
) -> Path:
    """
    Export the normalized SMPL surface directly from input_smpl.npz.

    This route is used by SOMA and SMPL/no-internal-tissue workflows,
    which do not require HIT to reconstruct the outer SMPL surface.
    """
    input_smpl_npz = Path(input_smpl_npz)

    if not input_smpl_npz.exists():
        raise FileNotFoundError(
            f"Normalized SMPL NPZ not found: {input_smpl_npz}"
        )

    data = np.load(
        input_smpl_npz,
        allow_pickle=True,
    )

    if "vertices" not in data.files:
        raise ValueError(
            "Normalized SMPL NPZ does not contain 'vertices'."
        )

    vertices = np.asarray(
        data["vertices"],
        dtype=np.float64,
    )

    if vertices.shape != (6890, 3):
        raise ValueError(
            "Expected normalized SMPL vertices with shape "
            f"(6890, 3), got {vertices.shape}."
        )

    scale_factor = float(scale_factor)

    if (
        not np.isfinite(scale_factor)
        or scale_factor <= 0
    ):
        raise ValueError(
            f"Invalid direct-SMPL height scale factor: "
            f"{scale_factor}"
        )

    if not np.isclose(scale_factor, 1.0):
        centre = (
            vertices.min(axis=0)
            + vertices.max(axis=0)
        ) / 2.0

        vertices = (
            centre
            + scale_factor
            * (vertices - centre)
        )

        print(
            "Applied direct SMPL height scale:",
            f"{scale_factor:.6f}",
            "centre:",
            centre.tolist(),
        )

    faces_path = (
        REFERENCE_DIR
        / "data"
        / "resources"
        / "smpl_faces.npy"
    )

    if not faces_path.exists():
        raise FileNotFoundError(
            f"SMPL topology not found: {faces_path}"
        )

    faces = np.asarray(
        np.load(faces_path),
        dtype=np.int64,
    )

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(
            f"Invalid SMPL face topology shape: {faces.shape}"
        )

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    if not mesh.is_watertight:
        raise ValueError(
            "Direct SMPL surface is not watertight."
        )

    paths["alignment"].mkdir(
        parents=True,
        exist_ok=True,
    )

    mesh.export(paths["smpl_surface"])

    print(
        "Exported direct SMPL surface:",
        paths["smpl_surface"],
    )
    print(
        "Direct SMPL height:",
        float(
            mesh.bounds[1, 1]
            - mesh.bounds[0, 1]
        ),
    )

    return paths["smpl_surface"]


def export_smpl_surface(
    raw_hit_out: Path,
    paths: dict[str, Path],
) -> Path:
    """
    Export the fitted SMPL surface reconstructed by HIT.

    Markus's alignment route re-fits SKEL to this surface. Therefore this
    mesh is used as both the scan and ``reference_smpl`` in SMPL-Fitting.
    """
    smpl_mesh = find_file(raw_hit_out, "smpl_mesh.obj")
    if smpl_mesh is None:
        raise FileNotFoundError(
            "Could not find smpl_mesh.obj from HIT output."
        )

    paths["alignment"].mkdir(parents=True, exist_ok=True)
    shutil.copy2(smpl_mesh, paths["smpl_surface"])
    return paths["smpl_surface"]


# ---------------------------------------------------------------------------
# SKEL re-fit through SMPL-Fitting
# ---------------------------------------------------------------------------


def write_skel_refit_runner(paths: dict[str, Path]) -> Path:
    """Generate a per-job wrapper around Markus's SMPL-Fitting route."""
    runner = paths["work"] / "run_skel_refit.py"

    runner_text = textwrap.dedent(
        f"""
        import argparse
        import os
        import random
        import shutil
        import sys
        from pathlib import Path

        import numpy as np
        import torch

        SIPP_REPO_DIR = Path({str(SIPP_REPO_DIR)!r})
        SMPL_FITTING_DIR = Path({str(SMPL_FITTING_DIR)!r})
        SKEL_DIR = Path({str(SKEL_DIR)!r})

        for candidate in [
            str(SMPL_FITTING_DIR),
            str(SKEL_DIR),
            str(SIPP_REPO_DIR),
        ]:
            if candidate not in sys.path:
                sys.path.insert(0, candidate)

        os.chdir(SIPP_REPO_DIR)

        import fit_body_model
        from src.bodyscan import mesh_utils
        from utils import (
            initialize_fit_bm_loss_weights,
            load_config,
            load_loss_weights_config,
            process_body_model_path,
            process_default_dtype,
            process_landmarks,
            process_visualize_steps,
            save_configs,
        )


        def flatten_config(config):
            cfg = {{}}
            cfg.update(config["fit_body_model_optimization"])
            cfg.update(config["datasets"])
            cfg.update(config["paths"])
            cfg.update(config["general"])
            cfg.update(config["web_visualization"])
            return cfg


        def choose_result_npz(output_dir):
            candidates = [
                path
                for path in sorted(output_dir.rglob("*.npz"))
                if path.name != "refitted_skel.npz"
            ]
            if not candidates:
                raise FileNotFoundError(
                    f"SMPL-Fitting created no NPZ output in {{output_dir}}"
                )

            preferred = [
                path for path in candidates
                if "ignored_segments" in path.name
            ]
            return preferred[0] if preferred else candidates[0]


        def main():
            parser = argparse.ArgumentParser()
            parser.add_argument("--scan-surface", required=True)
            parser.add_argument("--reference-smpl", required=True)
            parser.add_argument(
                "--gender",
                required=True,
                choices=["female", "male"],
            )
            parser.add_argument("--output-dir", required=True)
            parser.add_argument("--output-npz", required=True)
            parser.add_argument("--output-obj", required=True)
            args = parser.parse_args()

            scan_surface = Path(args.scan_surface).resolve()
            reference_smpl = Path(args.reference_smpl).resolve()
            output_dir = Path(args.output_dir).resolve()
            output_npz = Path(args.output_npz).resolve()
            output_obj = Path(args.output_obj).resolve()

            if not scan_surface.exists():
                raise FileNotFoundError(
                    f"Reduced scan surface not found: {{scan_surface}}"
                )

            if not reference_smpl.exists():
                raise FileNotFoundError(
                    f"Reference SMPL surface not found: {{reference_smpl}}"
                )

            output_dir.mkdir(parents=True, exist_ok=True)

            config_path = SMPL_FITTING_DIR / "configs" / "config.yaml"
            loss_path = (
                SMPL_FITTING_DIR
                / "configs"
                / "loss_weight_configs.yaml"
            )

            config = load_config(str(config_path))
            cfg = flatten_config(config)

            cfg["body_model"] = "skel"
            cfg["body_model_gender"] = (
                "FEMALE" if args.gender == "female" else "MALE"
            )

            empty_landmarks = output_dir / "empty_landmarks.json"
            empty_landmarks.write_text("{{}}", encoding="utf-8")

            cfg["use_landmarks"] = []
            cfg["landmark_path"] = str(empty_landmarks)
            cfg["ignore_segments"] = []
            cfg["volume_target"] = False
            cfg["scan_path"] = str(scan_surface)
            cfg["reference_smpl"] = str(reference_smpl)
            cfg["save_path"] = str(output_dir)
            cfg["pause_script_after_fitting"] = False
            cfg["visualize"] = False
            cfg["scale_scan"] = 1.0
            cfg["scale_landmarks"] = 1.0
            cfg["continue_run"] = None

            # Reproducible SKEL fitting.
            cfg["seed"] = 0
            random.seed(cfg["seed"])
            np.random.seed(cfg["seed"])
            torch.manual_seed(cfg["seed"])

            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cfg["seed"])

            try:
                torch.use_deterministic_algorithms(
                    True,
                    warn_only=True,
                )
            except TypeError:
                torch.use_deterministic_algorithms(True)

            cfg["body_models_path"] = os.getenv(
                "SMPL_FITTING_BODY_MODELS_DIR",
                str(SMPL_FITTING_DIR / "data" / "body_models"),
            )
            cfg["prior_path"] = os.getenv(
                "SMPL_FITTING_PRIOR_DIR",
                str(SMPL_FITTING_DIR / "data" / "prior"),
            )

            cfg["loss_weights"] = initialize_fit_bm_loss_weights(
                load_loss_weights_config(
                    which_strategy="fit_bm_loss_weight_strategy",
                    which_option="skel",
                    path=str(loss_path),
                )
            )

            cfg = process_default_dtype(cfg)
            cfg = process_visualize_steps(cfg)
            cfg = process_landmarks(cfg)
            cfg = process_body_model_path(cfg)

            # The scan already is the fitted SMPL surface in the target frame.
            cfg["init_params"] = {{
                "scale": torch.tensor(1.0),
                "trans": torch.zeros(3),
            }}

            save_configs(cfg)
            fit_body_model.fit_body_model_onto_scan(cfg)

            result_npz = choose_result_npz(output_dir)
            if result_npz.resolve() != output_npz:
                shutil.copy2(result_npz, output_npz)

            result = np.load(output_npz, allow_pickle=True)
            if "body_model" in result.files:
                body_model = str(np.asarray(result["body_model"]).item())
                if body_model.lower() != "skel":
                    raise ValueError(
                        f"Expected SKEL output, received {{body_model!r}}"
                    )

            mesh_utils.smpl_result_to_obj(
                result,
                str(output_obj),
                has_faces=False,
            )

            print("SKEL re-fit NPZ:", output_npz)
            print("SKEL re-fit surface:", output_obj)


        if __name__ == "__main__":
            main()
        """
    ).strip()

    runner.write_text(runner_text, encoding="utf-8")
    return runner



def create_reduced_smpl_surface(
    smpl_surface: Path,
    paths: dict[str, Path],
) -> Path:
    """
    Remove artifact-prone SMPL regions before the loose/SKEL refit,
    matching Markus's original body-scan pipeline.
    """
    import json

    import numpy as np
    import trimesh

    segmentation_path = (
        SMPL_FITTING_DIR / "smpl_vert_segmentation.json"
    )

    if not segmentation_path.exists():
        raise FileNotFoundError(
            f"Missing SMPL vertex segmentation: {segmentation_path}"
        )

    segmentation = json.loads(
        segmentation_path.read_text(encoding="utf-8")
    )

    ignored_segments = [
        "leftArm",
        "leftHandIndex1",
        "leftForeArm",
        "leftHand",
        "rightArm",
        "rightHandIndex1",
        "rightForeArm",
        "rightHand",
        "head",
        "neck",
    ]

    missing_keys = [
        name for name in ignored_segments
        if name not in segmentation
    ]
    if missing_keys:
        raise KeyError(
            f"Missing segmentation keys: {missing_keys}"
        )

    mesh = trimesh.load_mesh(
        smpl_surface,
        process=False,
    )

    ignored_vertices = np.unique(
        np.concatenate([
            np.asarray(segmentation[name], dtype=int)
            for name in ignored_segments
        ])
    )

    face_mask = ~np.any(
        np.isin(np.asarray(mesh.faces), ignored_vertices),
        axis=1,
    )

    reduced_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.faces)[face_mask],
        process=False,
    )
    reduced_mesh.remove_unreferenced_vertices()

    output = (
        paths["work"]
        / "alignment"
        / "fitted_smpl_surface_ignored_segments.obj"
    )
    reduced_mesh.export(output)

    if len(reduced_mesh.vertices) == 0 or len(reduced_mesh.faces) == 0:
        raise ValueError(
            "Reduced SMPL surface is empty after removing ignored segments."
        )

    print(
        "Reduced SMPL surface:",
        output,
        "vertices=",
        len(reduced_mesh.vertices),
        "faces=",
        len(reduced_mesh.faces),
    )

    return output


def run_skel_refit(
    scan_surface: Path,
    reference_smpl: Path,
    paths: dict[str, Path],
    gender: str,
) -> Path:
    if not SMPL_FITTING_DIR.exists():
        raise FileNotFoundError(
            f"SMPL-Fitting repository not found: {SMPL_FITTING_DIR}"
        )

    runner = write_skel_refit_runner(paths)
    smpl_fitting_python = resolve_executable(
        SMPL_FITTING_PYTHON,
        "SMPL-Fitting Python",
    )

    command = [
        smpl_fitting_python,
        str(runner),
        "--scan-surface",
        str(scan_surface),
        "--reference-smpl",
        str(reference_smpl),
        "--gender",
        gender,
        "--output-dir",
        str(paths["skel_refit"]),
        "--output-npz",
        str(paths["skel_refit_npz"]),
        "--output-obj",
        str(paths["skel_refit_obj"]),
    ]
    run_cmd(command, cwd=SIPP_REPO_DIR, log_file=paths["log"])

    if not paths["skel_refit_npz"].exists():
        raise FileNotFoundError(
            "SKEL re-fit completed, but refitted_skel.npz was not created."
        )
    if not paths["skel_refit_obj"].exists():
        raise FileNotFoundError(
            "SKEL re-fit completed, but refitted_skel_surface.obj was not "
            "created."
        )

    shutil.copy2(paths["skel_refit_obj"], paths["skel_surface"])
    return paths["skel_refit"]


# ---------------------------------------------------------------------------
# Alignment visualization and automatic validation
# ---------------------------------------------------------------------------


def _load_alignment_mesh(path: Path):
    import trimesh

    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        geometries = [
            geometry
            for geometry in mesh.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]
        if not geometries:
            raise ValueError(f"No mesh geometry found in {path}")
        mesh = trimesh.util.concatenate(geometries)

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Could not load {path} as a Trimesh")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh is empty: {path}")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Mesh contains NaN or infinity: {path}")
    return mesh


def _principal_axes(vertices: np.ndarray) -> np.ndarray:
    centered = vertices - vertices.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, order]


def create_alignment_report(paths: dict[str, Path]) -> dict:
    """Quantitatively verify that refitted SKEL and SMPL are in one frame."""
    from scipy.spatial import cKDTree

    smpl_mesh = _load_alignment_mesh(paths["smpl_surface"])
    skel_mesh = _load_alignment_mesh(paths["skel_surface"])

    smpl_vertices = np.asarray(smpl_mesh.vertices, dtype=float)
    skel_vertices = np.asarray(skel_mesh.vertices, dtype=float)

    smpl_centroid = smpl_vertices.mean(axis=0)
    skel_centroid = skel_vertices.mean(axis=0)
    centroid_delta = skel_centroid - smpl_centroid
    centroid_distance = float(np.linalg.norm(centroid_delta))

    smpl_extent = np.ptp(smpl_vertices, axis=0)
    skel_extent = np.ptp(skel_vertices, axis=0)
    if np.any(smpl_extent <= 0):
        raise ValueError("SMPL surface has a zero spatial extent.")
    extent_ratios = skel_extent / smpl_extent
    extent_ratio_error = float(np.max(np.abs(extent_ratios - 1.0)))

    smpl_axes = _principal_axes(smpl_vertices)
    skel_axes = _principal_axes(skel_vertices)
    pca_angles = []
    for index in range(3):
        cosine = float(
            np.clip(
                abs(np.dot(smpl_axes[:, index], skel_axes[:, index])),
                0.0,
                1.0,
            )
        )
        pca_angles.append(float(np.degrees(np.arccos(cosine))))
    max_pca_angle = max(pca_angles)

    skel_tree = cKDTree(skel_vertices)
    smpl_to_skel, _ = skel_tree.query(smpl_vertices, k=1)
    smpl_tree = cKDTree(smpl_vertices)
    skel_to_smpl, _ = smpl_tree.query(skel_vertices, k=1)
    symmetric_distances = np.concatenate([smpl_to_skel, skel_to_smpl])

    mean_distance = float(np.mean(symmetric_distances))
    median_distance = float(np.median(symmetric_distances))
    p95_distance = float(np.percentile(symmetric_distances, 95))
    max_distance = float(np.max(symmetric_distances))

    checks = {
        "centroid_distance": centroid_distance <= ALIGNMENT_MAX_CENTROID_M,
        "mean_surface_distance": (
            mean_distance <= ALIGNMENT_MAX_MEAN_DISTANCE_M
        ),
        "p95_surface_distance": (
            p95_distance <= ALIGNMENT_MAX_P95_DISTANCE_M
        ),
        "extent_ratio_error": (
            extent_ratio_error <= ALIGNMENT_MAX_EXTENT_RATIO_ERROR
        ),
        "pca_orientation": max_pca_angle <= ALIGNMENT_MAX_PCA_ANGLE_DEG,
    }

    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "max_centroid_distance_m": ALIGNMENT_MAX_CENTROID_M,
            "max_mean_surface_distance_m": ALIGNMENT_MAX_MEAN_DISTANCE_M,
            "max_p95_surface_distance_m": ALIGNMENT_MAX_P95_DISTANCE_M,
            "max_extent_ratio_error": ALIGNMENT_MAX_EXTENT_RATIO_ERROR,
            "max_pca_angle_deg": ALIGNMENT_MAX_PCA_ANGLE_DEG,
        },
        "smpl": {
            "vertices": int(len(smpl_vertices)),
            "faces": int(len(smpl_mesh.faces)),
            "centroid_m": smpl_centroid.tolist(),
            "extent_m": smpl_extent.tolist(),
        },
        "skel": {
            "vertices": int(len(skel_vertices)),
            "faces": int(len(skel_mesh.faces)),
            "centroid_m": skel_centroid.tolist(),
            "extent_m": skel_extent.tolist(),
        },
        "centroid_translation_m": centroid_delta.tolist(),
        "centroid_distance_m": centroid_distance,
        "extent_ratios": extent_ratios.tolist(),
        "max_extent_ratio_error": extent_ratio_error,
        "pca_axis_angles_deg": pca_angles,
        "max_pca_axis_angle_deg": max_pca_angle,
        "symmetric_nearest_vertex_distance_m": {
            "mean": mean_distance,
            "median": median_distance,
            "p95": p95_distance,
            "max": max_distance,
        },
    }
    write_json(paths["alignment_report"], report)

    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(
            "SMPL-SKEL alignment validation failed: " + ", ".join(failed)
        )

    return report


def create_alignment_visualization(
    paths: dict[str, Path],
) -> tuple[Path, dict]:
    """Create a GLB overlay and a numerical alignment report."""
    import trimesh

    smpl_mesh = _load_alignment_mesh(paths["smpl_surface"])
    skel_mesh = _load_alignment_mesh(paths["skel_surface"])

    smpl_mesh.visual.face_colors = np.tile(
        np.array([60, 120, 255, 115], dtype=np.uint8),
        (len(smpl_mesh.faces), 1),
    )
    skel_mesh.visual.face_colors = np.tile(
        np.array([255, 80, 80, 115], dtype=np.uint8),
        (len(skel_mesh.faces), 1),
    )

    scene = trimesh.Scene()
    scene.add_geometry(
        smpl_mesh,
        node_name="fitted_SMPL_surface",
        geom_name="fitted_SMPL_surface",
    )
    scene.add_geometry(
        skel_mesh,
        node_name="refitted_SKEL_surface",
        geom_name="refitted_SKEL_surface",
    )
    scene.export(paths["alignment_scene"])

    report = create_alignment_report(paths)

    paths["alignment_outputs"].mkdir(parents=True, exist_ok=True)
    for source in [
        paths["smpl_surface"],
        paths["skel_surface"],
        paths["alignment_scene"],
        paths["alignment_report"],
    ]:
        shutil.copy2(source, paths["alignment_outputs"] / source.name)

    return paths["alignment_scene"], report


# ---------------------------------------------------------------------------
# Compatibility layout expected by estimate_bsip.py
# ---------------------------------------------------------------------------


def normalize_smpl_and_skel_outputs(
    paths: dict[str, Path],
    smpl_surface: Path,
) -> None:
    """
    Create Markus's ``--model body`` folder structure.

    HIT's SMPL surface and tissue meshes already share one frame. Therefore
    the compatibility SMPL NPZ deliberately uses identity scale and zero
    translation, preventing ``adjust_hit_scaling`` from applying the uploaded
    SMPL transformation a second time.
    """
    loose_dir = paths["smpl_fit"] / "body" / "loose"
    loose_skel_dir = paths["smpl_fit"] / "body" / "loose_skel"
    loose_dir.mkdir(parents=True, exist_ok=True)
    loose_skel_dir.mkdir(parents=True, exist_ok=True)

    smpl_mesh = _load_alignment_mesh(paths["smpl_surface"])
    vertices = np.asarray(smpl_mesh.vertices, dtype=np.float32)

    smpl_obj = loose_dir / "bodyscan_ignored_segments.obj"
    smpl_npz = loose_dir / "bodyscan_ignored_segments.npz"
    skel_npz = loose_skel_dir / "bodyscan_ignored_segments.npz"
    skel_obj = loose_skel_dir / "bodyscan_ignored_segments.obj"

    shutil.copy2(smpl_surface, smpl_obj)
    np.savez(
        smpl_npz,
        body_model=np.array("smpl"),
        vertices=vertices,
        pose=np.zeros((1, 72), dtype=np.float32),
        shape=np.zeros((1, 10), dtype=np.float32),
        trans=np.zeros(3, dtype=np.float32),
        scale=np.array(1.0, dtype=np.float32),
        name=np.array("bodyscan"),
        scan_index=np.arange(len(vertices), dtype=np.int64),
    )

    if not paths["skel_refit_npz"].exists():
        raise FileNotFoundError(
            f"Missing SKEL re-fit NPZ: {paths['skel_refit_npz']}"
        )

    shutil.copy2(paths["skel_refit_npz"], skel_npz)
    shutil.copy2(paths["skel_surface"], skel_obj)



# ---------------------------------------------------------------------------
# SOMA S1 anatomy registration
# ---------------------------------------------------------------------------


def prepare_soma_anatomy(
    paths: dict[str, Path],
    gender: str,
) -> dict[str, object]:
    """
    Register the fixed SOMA S1 T-pose anatomy to the participant-specific
    neutral SKEL fit.

    This reproduces the validated Week 11 SOMA regional-registration
    workflow while leaving the source S1 assets read-only.
    """
    if not SOMA_S1_DIR.exists():
        raise FileNotFoundError(
            f"SOMA S1 asset directory not found: {SOMA_S1_DIR}"
        )

    required_assets = [
        SOMA_S1_DIR / "canonical.npz",
        SOMA_S1_DIR / "shot_001.npz",
        SOMA_S1_DIR
        / "layers"
        / "tpose"
        / "skin_layer_tpose_modified.obj",
        SOMA_S1_DIR
        / "layers"
        / "tpose"
        / "musc_mesh-S1-TPose.obj",
        SOMA_S1_DIR
        / "layers"
        / "tpose"
        / "skel_mesh-S1-TPose.obj",
    ]

    missing = [
        str(path)
        for path in required_assets
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required SOMA S1 assets: "
            + ", ".join(missing)
        )

    if not paths["skel_refit_npz"].is_file():
        raise FileNotFoundError(
            f"Missing participant SKEL re-fit: "
            f"{paths['skel_refit_npz']}"
        )

    # The SIPP reference repository is mounted at /data/reference.
    # Import here so the worker uses the exact same SKEL implementation
    # already used by estimate_bsip.py.
    if str(SIPP_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(SIPP_REPO_DIR))

    from src.bodyscan import mesh_utils
    from SKEL.skel import kin_skel

    # SOMA S1 anatomy is in T-pose. Register it against the participant
    # SKEL fit in neutral pose while preserving the fitted shape, scale,
    # and translation.
    paths["soma"].mkdir(
        parents=True,
        exist_ok=True,
    )

    neutral_skel_npz = (
        paths["soma"]
        / "participant_skel_neutral.npz"
    )

    fitted_skel = np.load(
        paths["skel_refit_npz"],
        allow_pickle=True,
    )

    neutral_payload = {
        key: fitted_skel[key]
        for key in fitted_skel.files
    }

    if "pose" not in neutral_payload:
        raise ValueError(
            "Participant SKEL fit does not contain pose parameters."
        )

    neutral_payload["pose"] = np.zeros_like(
        neutral_payload["pose"]
    )

    np.savez(
        neutral_skel_npz,
        **neutral_payload,
    )

    skel_result = mesh_utils.get_skel_output(
        str(neutral_skel_npz),
        gender,
    )

    participant_joints = np.asarray(
        skel_result["joints"],
        dtype=float,
    ).reshape(24, 3)

    participant_joint_names = list(
        kin_skel.skel_joints_name
    )

    result = align_soma_to_participant(
        participant_joints=participant_joints,
        participant_joint_names=participant_joint_names,
        soma_s1_root=SOMA_S1_DIR,
        output_dir=paths["soma"],
    )

    return result


# ---------------------------------------------------------------------------
# BSIP estimation through Blender
# ---------------------------------------------------------------------------


def _blender_extra_paths() -> list[str]:
    candidates = []
    if BLENDER_SITE_DIR:
        candidates.append(str(Path(BLENDER_SITE_DIR).expanduser()))

    candidates.extend(
        [
            str(SIPP_REPO_DIR),
            str(REFERENCE_DIR),
            str(HIT_DIR),
            str(SKEL_DIR),
            str(SMPL_FITTING_DIR),
        ]
    )

    configured = os.getenv("BLENDER_EXTRA_PYTHONPATH", "").strip()
    if configured:
        candidates.extend(configured.split(os.pathsep))

    unique = []
    for candidate in candidates:
        candidate = str(candidate).strip()
        if candidate and candidate not in unique:
            unique.append(candidate)
    return unique


def _export_bsip_dataframe_to_csv(result: pd.DataFrame, path: Path) -> None:
    required = {"segment", "mass", "mass_center", "inertia"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(
            f"BSIP dataframe is missing columns: {sorted(missing)}"
        )

    rows = []
    for _, row in result.iterrows():
        com = np.asarray(row["mass_center"], dtype=float).reshape(-1)
        inertia = np.asarray(row["inertia"], dtype=float)
        if com.size != 3:
            raise ValueError(
                f"Invalid COM shape for {row['segment']}: {com.shape}"
            )
        if inertia.size != 9:
            raise ValueError(
                f"Invalid inertia shape for {row['segment']}: "
                f"{inertia.shape}"
            )
        inertia = inertia.reshape(3, 3)

        rows.append(
            {
                "segment": str(row["segment"]),
                "mass_kg": float(row["mass"]),
                "com_x_m": com[0],
                "com_y_m": com[1],
                "com_z_m": com[2],
                "Ixx_kg_m2": inertia[0, 0],
                "Iyy_kg_m2": inertia[1, 1],
                "Izz_kg_m2": inertia[2, 2],
                "Ixy_kg_m2": inertia[0, 1],
                "Ixz_kg_m2": inertia[0, 2],
                "Iyz_kg_m2": inertia[1, 2],
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)



SOMA_HULL_ARM_SEGMENTS = (
    "humerus_r",
    "ulna_r",
    "hand_r",
    "humerus_l",
    "ulna_l",
    "hand_l",
)


def merge_soma_with_hull_arms(
    soma_unscaled_csv: Path,
    hull_unscaled_pickle: Path,
    target_mass: float,
    output_pickle: Path,
    output_csv: Path,
) -> dict:
    """
    Combine density-derived SOMA trunk/lower-body BSIPs with
    density-derived SMPL outer-hull arm BSIPs.

    Both sources are merged before applying a single global
    participant-mass normalization.

    SOMA provides:
      toes/calcn/tibia/femur L/R + pelvis + lumbar_body

    SMPL outer hull provides:
      humerus/ulna/hand L/R

    Radius remains handled by the existing OpenSim fallback,
    matching the existing hull-arm workflow.
    """
    soma_unscaled_csv = Path(soma_unscaled_csv)
    hull_unscaled_pickle = Path(hull_unscaled_pickle)
    output_pickle = Path(output_pickle)
    output_csv = Path(output_csv)

    if not soma_unscaled_csv.is_file():
        raise FileNotFoundError(
            f"Unscaled SOMA BSIPs not found: {soma_unscaled_csv}"
        )

    if not hull_unscaled_pickle.is_file():
        raise FileNotFoundError(
            "Unscaled hull BSIPs not found: "
            f"{hull_unscaled_pickle}"
        )

    soma_raw = pd.read_csv(soma_unscaled_csv)

    soma_required = {
        "segment",
        "mass_kg_raw",
        "com_x_m",
        "com_y_m",
        "com_z_m",
        "Ixx_kg_m2_raw",
        "Iyy_kg_m2_raw",
        "Izz_kg_m2_raw",
        "Ixy_kg_m2_raw",
        "Ixz_kg_m2_raw",
        "Iyz_kg_m2_raw",
    }

    missing = soma_required.difference(
        soma_raw.columns
    )
    if missing:
        raise ValueError(
            "Unscaled SOMA CSV is missing columns: "
            f"{sorted(missing)}"
        )

    soma_rows = []

    for _, row in soma_raw.iterrows():
        inertia = np.array(
            [
                [
                    row["Ixx_kg_m2_raw"],
                    row["Ixy_kg_m2_raw"],
                    row["Ixz_kg_m2_raw"],
                ],
                [
                    row["Ixy_kg_m2_raw"],
                    row["Iyy_kg_m2_raw"],
                    row["Iyz_kg_m2_raw"],
                ],
                [
                    row["Ixz_kg_m2_raw"],
                    row["Iyz_kg_m2_raw"],
                    row["Izz_kg_m2_raw"],
                ],
            ],
            dtype=float,
        )

        soma_rows.append(
            {
                "segment": str(row["segment"]),
                "mass": float(row["mass_kg_raw"]),
                "mass_center": np.array(
                    [
                        row["com_x_m"],
                        row["com_y_m"],
                        row["com_z_m"],
                    ],
                    dtype=float,
                ),
                "inertia": inertia,
            }
        )

    soma_df = pd.DataFrame(soma_rows)

    hull_raw = pd.read_pickle(
        hull_unscaled_pickle
    )

    required = {
        "segment",
        "mass",
        "mass_center",
        "inertia",
    }

    missing = required.difference(
        hull_raw.columns
    )
    if missing:
        raise ValueError(
            "Unscaled hull BSIPs are missing columns: "
            f"{sorted(missing)}"
        )

    hull_arms = hull_raw[
        hull_raw["segment"].astype(str).isin(
            SOMA_HULL_ARM_SEGMENTS
        )
    ].copy()

    arm_counts = (
        hull_arms["segment"]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    bad_arms = [
        arm
        for arm in SOMA_HULL_ARM_SEGMENTS
        if arm_counts.get(arm, 0) != 1
    ]

    if bad_arms:
        raise ValueError(
            "Expected exactly one unscaled hull BSIP "
            "row for every arm segment. Invalid: "
            f"{bad_arms}"
        )

    combined = pd.concat(
        [
            soma_df,
            hull_arms[
                [
                    "segment",
                    "mass",
                    "mass_center",
                    "inertia",
                ]
            ],
        ],
        ignore_index=True,
    )

    duplicated = (
        combined["segment"]
        .astype(str)
        .duplicated()
    )

    if duplicated.any():
        raise ValueError(
            "Duplicate BSIP segments after SOMA/arm merge: "
            + ", ".join(
                combined.loc[
                    duplicated,
                    "segment",
                ].astype(str)
            )
        )

    raw_total_mass = float(
        combined["mass"].sum()
    )

    if (
        not np.isfinite(raw_total_mass)
        or raw_total_mass <= 0
    ):
        raise ValueError(
            "Invalid combined raw SOMA + hull-arm "
            f"mass: {raw_total_mass}"
        )

    target_mass = float(target_mass)

    scale = (
        target_mass
        / raw_total_mass
    )

    combined["mass"] = (
        combined["mass"].astype(float)
        * scale
    )

    combined["inertia"] = (
        combined["inertia"].apply(
            lambda value:
            np.asarray(
                value,
                dtype=float,
            ) * scale
        )
    )

    final_mass = float(
        combined["mass"].sum()
    )

    output_pickle.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_pickle(
        output_pickle
    )

    _export_bsip_dataframe_to_csv(
        combined,
        output_csv,
    )

    return {
        "soma_raw_mass_kg": float(
            soma_df["mass"].sum()
        ),
        "hull_arm_raw_mass_kg": float(
            hull_arms["mass"].sum()
        ),
        "combined_raw_mass_kg": raw_total_mass,
        "normalization_factor": scale,
        "normalized_mass_kg": final_mass,
        "arm_segments": list(
            SOMA_HULL_ARM_SEGMENTS
        ),
    }


def run_estimate_bsip(
    paths: dict[str, Path],
    gender: str,
    mass: float,
    tissue_model: str = "hit",
    raw_csv_override: Path | None = None,
    publish_raw_output: bool = True,
    unscaled_pickle: Path | None = None,
) -> tuple[Path, Path]:
    """
    Estimate BSIPs using one of the supported tissue models.

    tissue_model:
        hit  -> existing HIT + SKEL workflow
        soma -> validated SOMA S1 regional anatomy workflow
        smpl -> SMPL outer surface only; no internal tissue estimation
    """
    tissue_model = str(tissue_model).strip().lower()

    if tissue_model not in {"hit", "soma", "smpl"}:
        raise ValueError(
            "Invalid tissue_model. Expected one of: "
            "'hit', 'soma', 'smpl'."
        )

    if tissue_model == "hit":
        pipeline = "HIT"
        use_skel = True
        expected_pickle = (
            paths["bsip"] / "HIT_body_loose_w_skel.pkl"
        )

    elif tissue_model == "smpl":
        pipeline = "SMPL"
        use_skel = False
        expected_pickle = (
            paths["bsip"] / "SMPL_body_loose.pkl"
        )

    else:
        pipeline = "SOMA"
        use_skel = False
        expected_pickle = (
            paths["bsip"] / "SOMA_body_loose.pkl"
        )

    raw_csv = (
        Path(raw_csv_override)
        if raw_csv_override is not None
        else paths["raw_bsip_csv"]
    )

    args = [
        "--pipeline",
        pipeline,
        "--model",
        "body",
        "--hull",
        "loose",
        "--input_path",
        str(paths["bodyhull"]),
        "--output_path",
        str(paths["bsip"]),
        "--mass",
        str(mass),
        "--gender",
        gender,
    ]

    if unscaled_pickle is not None:
        unscaled_pickle = Path(unscaled_pickle)
        unscaled_pickle.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Never accept an unscaled file left by a failed run.
        if unscaled_pickle.exists():
            unscaled_pickle.unlink()

        args.extend([
            "--raw_output_path",
            str(unscaled_pickle),
        ])

    if use_skel:
        args.extend([
            "--use_skel",
            "True",
        ])

    if env_flag("BSIP_DEBUG", False):
        args.extend([
            "--debug",
            "True",
        ])

    use_blender = env_flag(
        "USE_BLENDER_FOR_BSIP",
        True,
    )

    if tissue_model == "soma" and not use_blender:
        raise RuntimeError(
            "SOMA BSIP estimation requires Blender "
            "because SOMA segmentation uses bpy."
        )

    if use_blender:
        blender_script = (
            paths["work"]
            / "run_estimate_bsip_blender.py"
        )

        estimate_script = (
            SIPP_REPO_DIR
            / "src"
            / "bodyscan"
            / "estimate_bsip.py"
        )

        if tissue_model != "soma":
            if not estimate_script.exists():
                raise FileNotFoundError(
                    "estimate_bsip.py not found: "
                    f"{estimate_script}"
                )

        script_text = textwrap.dedent(
            f"""
            import runpy
            import sys
            import traceback
            from pathlib import Path

            try:
                extra_paths = {_blender_extra_paths()!r}

                for path in reversed(extra_paths):
                    if path and path not in sys.path:
                        sys.path.insert(0, path)

                import numpy as np
                import pandas as pd

                expected_pickle = Path(
                    {str(expected_pickle)!r}
                )
                raw_csv = Path(
                    {str(raw_csv)!r}
                )

                tissue_model = {tissue_model!r}

                if tissue_model == "soma":
                    from processor.soma_bsip import (
                        estimate_soma_bsip,
                    )

                    estimate_soma_bsip(
                        soma_dir=Path(
                            {str(paths["soma"])!r}
                        ),
                        skel_npz=Path(
                            {str(paths["soma"] / "participant_skel_neutral.npz")!r}
                        ),
                        gender={gender!r},
                        mass=float({float(mass)!r}),
                        output_pickle=expected_pickle,
                        unscaled_csv=Path(
                            {str(paths["bsip"] / "soma_density_raw.csv")!r}
                        ),
                    )

                else:
                    sys.argv = [
                        "estimate_bsip.py"
                    ] + {args!r}

                    runpy.run_path(
                        {str(estimate_script)!r},
                        run_name="__main__",
                    )

                if not expected_pickle.exists():
                    raise FileNotFoundError(
                        "Expected BSIP pickle not created: "
                        f"{{expected_pickle}}"
                    )

                result = pd.read_pickle(
                    expected_pickle
                )

                rows = []

                for _, row in result.iterrows():
                    com = np.asarray(
                        row["mass_center"],
                        dtype=float,
                    ).reshape(3)

                    inertia = np.asarray(
                        row["inertia"],
                        dtype=float,
                    ).reshape(3, 3)

                    rows.append({{
                        "segment": str(
                            row["segment"]
                        ),
                        "mass_kg": float(
                            row["mass"]
                        ),
                        "com_x_m": com[0],
                        "com_y_m": com[1],
                        "com_z_m": com[2],
                        "Ixx_kg_m2": inertia[0, 0],
                        "Iyy_kg_m2": inertia[1, 1],
                        "Izz_kg_m2": inertia[2, 2],
                        "Ixy_kg_m2": inertia[0, 1],
                        "Ixz_kg_m2": inertia[0, 2],
                        "Iyz_kg_m2": inertia[1, 2],
                    }})

                raw_csv.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                pd.DataFrame(rows).to_csv(
                    raw_csv,
                    index=False,
                )

                print(
                    "Tissue model:",
                    tissue_model,
                )
                print(
                    "BSIP pickle:",
                    expected_pickle,
                )
                print(
                    "Raw BSIP CSV:",
                    raw_csv,
                )

            except Exception:
                traceback.print_exc()
                sys.exit(1)
            """
        ).strip()

        blender_script.write_text(
            script_text,
            encoding="utf-8",
        )

        command = [
            resolve_blender_executable(),
            "--background",
            "--python",
            str(blender_script),
        ]

        if tissue_model == "soma":
            # Blender currently completes the SOMA calculation successfully
            # but may segfault while shutting down (addon cleanup).
            #
            # Never accept stale output from a previous attempt.
            for stale_path in (
                expected_pickle,
                raw_csv,
            ):
                if stale_path.exists():
                    stale_path.unlink()

            with paths["log"].open(
                "a",
                encoding="utf-8",
            ) as log_handle:
                result = subprocess.run(
                    command,
                    cwd=str(SIPP_REPO_DIR),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )

            if result.returncode != 0:
                shutdown_segfault = (
                    result.returncode in {-11, 139}
                )

                outputs_exist = (
                    expected_pickle.is_file()
                    and raw_csv.is_file()
                    and expected_pickle.stat().st_size > 0
                    and raw_csv.stat().st_size > 0
                )

                outputs_valid = False

                if outputs_exist:
                    try:
                        check_pickle = pd.read_pickle(
                            expected_pickle
                        )
                        check_csv = pd.read_csv(
                            raw_csv
                        )

                        outputs_valid = (
                            not check_pickle.empty
                            and not check_csv.empty
                            and {
                                "segment",
                                "mass",
                                "mass_center",
                                "inertia",
                            }.issubset(check_pickle.columns)
                            and RAW_BSIP_COLUMNS.issubset(
                                check_csv.columns
                            )
                        )
                    except Exception:
                        outputs_valid = False

                if shutdown_segfault and outputs_valid:
                    warning = (
                        "WARNING: Blender exited with "
                        f"{result.returncode} during shutdown "
                        "after successfully writing validated "
                        "SOMA BSIP outputs. Continuing."
                    )
                    print(warning)

                    with paths["log"].open(
                        "a",
                        encoding="utf-8",
                    ) as log_handle:
                        log_handle.write(
                            "\n" + warning + "\n"
                        )
                else:
                    raise RuntimeError(
                        "SOMA Blender execution failed with "
                        f"exit code {result.returncode}. "
                        f"See {paths['log']}"
                    )
        else:
            run_cmd(
                command,
                cwd=SIPP_REPO_DIR,
                log_file=paths["log"],
            )

    else:
        current_python = resolve_executable(
            sys.executable,
            "Worker Python",
        )

        command = [
            current_python,
            str(
                SIPP_REPO_DIR
                / "src"
                / "bodyscan"
                / "estimate_bsip.py"
            ),
            *args,
        ]

        run_cmd(
            command,
            cwd=SIPP_REPO_DIR,
            log_file=paths["log"],
        )

        if not expected_pickle.exists():
            raise FileNotFoundError(
                "Expected BSIP pickle not created: "
                f"{expected_pickle}"
            )

        result = pd.read_pickle(
            expected_pickle
        )

        _export_bsip_dataframe_to_csv(
            result,
            raw_csv,
        )

    if not expected_pickle.exists():
        raise FileNotFoundError(
            "BSIP estimation produced no pickle: "
            f"{expected_pickle}"
        )

    if not raw_csv.exists():
        raise FileNotFoundError(
            "BSIP estimation produced no neutral CSV: "
            f"{raw_csv}"
        )

    if unscaled_pickle is not None:
        if not unscaled_pickle.is_file():
            raise FileNotFoundError(
                "Requested unscaled BSIP output was not created: "
                f"{unscaled_pickle}"
            )

    if publish_raw_output:
        shutil.copy2(
            raw_csv,
            paths["raw_bsip_output_csv"],
        )

    return expected_pickle, raw_csv


# ---------------------------------------------------------------------------
# Raw BSIP validation and OpenSim conversion
# ---------------------------------------------------------------------------


def _row_com(row: pd.Series) -> np.ndarray:
    return np.array(
        [row["com_x_m"], row["com_y_m"], row["com_z_m"]],
        dtype=float,
    )


def _row_inertia(row: pd.Series) -> np.ndarray:
    return np.array(
        [
            [row["Ixx_kg_m2"], row["Ixy_kg_m2"], row["Ixz_kg_m2"]],
            [row["Ixy_kg_m2"], row["Iyy_kg_m2"], row["Iyz_kg_m2"]],
            [row["Ixz_kg_m2"], row["Iyz_kg_m2"], row["Izz_kg_m2"]],
        ],
        dtype=float,
    )


def validate_bsip_output(
    raw_bsip_csv: Path,
    expected_mass: float,
    validation_path: Path,
) -> dict:
    """
    Validate raw BSIPs while allowing only known hand/toe fallback rows.

    Core body segments must have finite COM and inertia values with positive
    principal inertias. All masses must remain finite and positive because the
    raw mass sum is used to preserve the requested participant mass.
    """
    dataframe = pd.read_csv(raw_bsip_csv)
    missing_columns = RAW_BSIP_COLUMNS.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Raw BSIP CSV is missing columns: {sorted(missing_columns)}"
        )

    segments = set(dataframe["segment"].astype(str))
    missing_core = sorted(REQUIRED_CORE_SEGMENTS.difference(segments))
    if missing_core:
        raise ValueError(
            f"Raw BSIP output is missing core segments: {missing_core}"
        )

    invalid_core: list[dict] = []
    fallback_rows: list[dict] = []
    valid_segments: list[str] = []

    for _, row in dataframe.iterrows():
        segment = str(row["segment"])
        mass = float(row["mass_kg"])
        com = _row_com(row)
        inertia = _row_inertia(row)
        reasons = []

        if not np.isfinite(mass) or mass <= 0:
            reasons.append("mass is not finite and positive")

        if not np.isfinite(com).all():
            reasons.append("COM contains NaN or infinity")

        principal = np.full(3, np.nan)
        if not np.isfinite(inertia).all():
            reasons.append("inertia contains NaN or infinity")
        else:
            symmetric = 0.5 * (inertia + inertia.T)
            try:
                principal = np.linalg.eigvalsh(symmetric)
                if not np.isfinite(principal).all():
                    reasons.append("principal inertia is non-finite")
                elif np.any(principal <= 0):
                    reasons.append("principal inertia is not positive")
            except np.linalg.LinAlgError as error:
                reasons.append(f"eigenvalue calculation failed: {error}")

        item = {
            "segment": segment,
            "reasons": reasons,
            "mass_kg": mass,
            "principal_inertias": principal.tolist(),
        }

        if reasons:
            if (
                segment in ALLOWED_RAW_BSIP_FALLBACK_SEGMENTS
                and np.isfinite(mass)
                and mass > 0
            ):
                fallback_rows.append(item)
            else:
                invalid_core.append(item)
        else:
            valid_segments.append(segment)

    total_mass = float(dataframe["mass_kg"].sum())
    mass_tolerance = max(0.05, abs(expected_mass) * 0.001)
    mass_valid = bool(
        np.isfinite(total_mass)
        and abs(total_mass - expected_mass) <= mass_tolerance
    )

    report = {
        "passed": not invalid_core and mass_valid,
        "raw_total_mass_kg": total_mass,
        "expected_mass_kg": float(expected_mass),
        "mass_tolerance_kg": mass_tolerance,
        "mass_valid": mass_valid,
        "valid_segments": sorted(valid_segments),
        "fallback_segments": sorted(
            item["segment"] for item in fallback_rows
        ),
        "fallback_details": fallback_rows,
        "invalid_segments": invalid_core,
        "model_default_segments": sorted(MODEL_DEFAULT_SEGMENTS),
    }
    write_json(validation_path, report)

    if invalid_core:
        details = "; ".join(
            f"{item['segment']}: {', '.join(item['reasons'])}"
            for item in invalid_core
        )
        raise ValueError(f"Raw BSIP validation failed: {details}")

    if not mass_valid:
        raise ValueError(
            "Raw BSIP total mass does not match the requested mass: "
            f"{total_mass:.6f} kg versus {expected_mass:.6f} kg"
        )

    return report


def write_bsip_to_opensim(
    input_osim: Path,
    raw_bsip_csv: Path,
    output_osim: Path,
    personalized_bsip_csv: Path,
    validation_json: Path,
    expected_mass: float,
    log_file: Path,
    arms_from_hull: bool = False,
) -> None:
    """Insert validated BSIPs into the uploaded OpenSim model."""
    opensim_python = resolve_executable(OPENSIM_PYTHON, "OpenSim Python")
    runner_script = output_osim.parent / "write_bsip_to_opensim_runner.py"

    runner_script.write_text(
        textwrap.dedent(
            f"""
            import json
            import sys
            from pathlib import Path

            import numpy as np
            import pandas as pd

            sys.path.insert(0, {str(SIPP_REPO_DIR)!r})
            from src.opensim import opensim_utils

            input_osim = Path({str(input_osim)!r})
            raw_bsip_csv = Path({str(raw_bsip_csv)!r})
            output_osim = Path({str(output_osim)!r})
            personalized_bsip_csv = Path({str(personalized_bsip_csv)!r})
            validation_json = Path({str(validation_json)!r})
            expected_mass = float({float(expected_mass)!r})
            arms_from_hull = {bool(arms_from_hull)!r}

            raw = pd.read_csv(raw_bsip_csv)
            required = {RAW_BSIP_COLUMNS!r}
            missing = required.difference(raw.columns)
            if missing:
                raise ValueError(
                    f"Raw BSIP CSV is missing columns: {{sorted(missing)}}"
                )

            rows = []
            for _, row in raw.iterrows():
                com = np.array([
                    row["com_x_m"],
                    row["com_y_m"],
                    row["com_z_m"],
                ], dtype=float)
                inertia = np.array([
                    [
                        row["Ixx_kg_m2"],
                        row["Ixy_kg_m2"],
                        row["Ixz_kg_m2"],
                    ],
                    [
                        row["Ixy_kg_m2"],
                        row["Iyy_kg_m2"],
                        row["Iyz_kg_m2"],
                    ],
                    [
                        row["Ixz_kg_m2"],
                        row["Iyz_kg_m2"],
                        row["Izz_kg_m2"],
                    ],
                ], dtype=float)
                rows.append({{
                    "segment": str(row["segment"]),
                    "mass": float(row["mass_kg"]),
                    "mass_center": com,
                    "inertia": inertia,
                }})

            hull_bsip = pd.DataFrame(rows)
            model = opensim_utils.get_model(str(input_osim))

            personalized_bsip, personalized_model = (
                opensim_utils.hull_bsip_to_opensim(
                    hull_bsip.copy(),
                    model,
                    arms_from_hull=arms_from_hull,
                    extra_shoe_weight=0,
                    keep_bodies=False,
                )
            )

            output_osim.parent.mkdir(parents=True, exist_ok=True)
            opensim_utils.save_opensim_model(
                personalized_model,
                str(output_osim),
            )

            report_rows = []
            for _, row in personalized_bsip.iterrows():
                com = np.asarray(row["mass_center"], dtype=float).reshape(3)
                inertia = np.asarray(row["inertia"], dtype=float).reshape(3, 3)
                report_rows.append({{
                    "name": str(row["name"]),
                    "mass_kg": float(row["mass"]),
                    "com_x_m": com[0],
                    "com_y_m": com[1],
                    "com_z_m": com[2],
                    "Ixx_kg_m2": inertia[0, 0],
                    "Iyy_kg_m2": inertia[1, 1],
                    "Izz_kg_m2": inertia[2, 2],
                    "Ixy_kg_m2": inertia[0, 1],
                    "Ixz_kg_m2": inertia[0, 2],
                    "Iyz_kg_m2": inertia[1, 2],
                }})

            personalized_report = pd.DataFrame(report_rows)
            personalized_bsip_csv.parent.mkdir(parents=True, exist_ok=True)
            personalized_report.to_csv(personalized_bsip_csv, index=False)

            # Re-open the saved model so validation checks the actual XML output.
            saved_model = opensim_utils.get_model(str(output_osim))
            model_bsip = opensim_utils.get_bsip_dataframe(saved_model)

            invalid = []
            principal_inertia_failures = []
            for _, row in model_bsip.iterrows():
                name = str(row["name"])
                mass = float(row["mass"])
                com = np.asarray(row["mass_center"], dtype=float).reshape(3)
                inertia = np.asarray(row["inertia"], dtype=float).reshape(3, 3)

                if (
                    not np.isfinite(mass)
                    or mass <= 0
                    or not np.isfinite(com).all()
                    or not np.isfinite(inertia).all()
                ):
                    invalid.append(name)
                    continue

                principal = np.linalg.eigvalsh(0.5 * (inertia + inertia.T))
                if not np.isfinite(principal).all() or np.any(principal <= 0):
                    principal_inertia_failures.append(name)

            total_mass = float(model_bsip["mass"].sum())
            mass_valid = abs(total_mass - expected_mass) <= 0.01
            validation = {{
                "passed": (
                    not invalid
                    and not principal_inertia_failures
                    and mass_valid
                ),
                "number_of_bodies": int(len(model_bsip)),
                "total_model_mass_kg": total_mass,
                "expected_mass_kg": expected_mass,
                "mass_tolerance_kg": 0.01,
                "mass_valid": mass_valid,
                "invalid_bodies": invalid,
                "nonpositive_principal_inertia_bodies": (
                    principal_inertia_failures
                ),
                "model_default_segments": {sorted(MODEL_DEFAULT_SEGMENTS)!r},
            }}
            validation_json.write_text(
                json.dumps(validation, indent=2),
                encoding="utf-8",
            )

            if not validation["passed"]:
                raise ValueError(
                    "Personalized OpenSim validation failed: "
                    f"{{validation}}"
                )

            print("Saved personalized OpenSim model to", output_osim)
            print("Saved personalized BSIP CSV to", personalized_bsip_csv)
            print("Final OpenSim mass:", total_mass)
            """
        ).strip(),
        encoding="utf-8",
    )

    run_cmd(
        [opensim_python, str(runner_script)],
        cwd=SIPP_REPO_DIR,
        log_file=log_file,
    )

    for required_path in [
        output_osim,
        personalized_bsip_csv,
        validation_json,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(
                f"OpenSim conversion did not create: {required_path}"
            )


def copy_final_mesh_artifacts(
    paths: dict[str, Path],
    normalized_hit_dir: Path,
) -> None:
    paths["meshes_outputs"].mkdir(parents=True, exist_ok=True)
    paths["hit_meshes_outputs"].mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        paths["smpl_surface"],
        paths["meshes_outputs"] / "fitted_smpl_surface.obj",
    )
    shutil.copy2(
        paths["skel_surface"],
        paths["meshes_outputs"] / "refitted_skel_surface.obj",
    )
    shutil.copy2(
        paths["skel_refit_npz"],
        paths["meshes_outputs"] / "refitted_skel.npz",
    )

    for name in [
        "AT_mesh.obj",
        "BT_mesh.obj",
        "LT_mesh.obj",
        "smpl_mesh.obj",
    ]:
        source = normalized_hit_dir / name
        if source.exists():
            shutil.copy2(source, paths["hit_meshes_outputs"] / name)


# ---------------------------------------------------------------------------
# Main UI worker pipeline
# ---------------------------------------------------------------------------


def run_sipp_web_pipeline(
    job_id: str,
    status: dict,
    gender: str,
    mass: float,
    read_status,
    write_status,
    add_step,
    create_package,
    create_placeholder_step_images,
    tissue_model: str = "soma",
) -> None:
    """
    Execute the real SMPL + OpenSim SIPP workflow for one UI job.

    Input:
      jobs/{job_id}/inputs/input_smpl.pkl
      jobs/{job_id}/inputs/input_model.osim

    Main output:
      jobs/{job_id}/outputs/personalized_model.osim
    """
    paths = prepare_job_paths(job_id)

    input_smpl_pkl = (
        paths["inputs"] / "input_smpl.pkl"
    )
    input_smpl_npz = (
        paths["inputs"] / "input_smpl.npz"
    )
    input_osim = (
        paths["inputs"] / "input_model.osim"
    )
    output_osim = (
        paths["outputs"] / "personalized_model.osim"
    )

    tissue_model = str(tissue_model).strip().lower()

    if tissue_model not in {
        "soma",
        "hit",
        "smpl",
    }:
        raise ValueError(
            "Invalid tissue_model. Expected one of: "
            "'soma', 'hit', 'smpl'."
        )

    if tissue_model == "hit":
        if not input_smpl_pkl.exists():
            raise FileNotFoundError(
                "Missing normalized HIT-compatible SMPL input: "
                f"{input_smpl_pkl}"
            )
    else:
        if not input_smpl_npz.exists():
            raise FileNotFoundError(
                "Missing normalized direct SMPL input: "
                f"{input_smpl_npz}"
            )

    if not input_osim.exists():
        raise FileNotFoundError(
            f"Missing OpenSim input: {input_osim}"
        )

    gender = str(gender).lower().strip()
    mass = float(mass)

    if gender not in {"female", "male"}:
        raise ValueError(
            "Invalid gender passed to SIPP pipeline. Expected 'female' or "
            "'male'."
        )
    if not 20 <= mass <= 300:
        raise ValueError(
            "Body mass passed to SIPP pipeline must be between 20 and 300 kg."
        )

    processing_log = {
        "job_id": job_id,
        "mode": status.get("mode", "SMPL_OPENSIM"),
        "processor": "real_sipp_web_pipeline",
        "alignment_method": "smpl_fitting_skel_refit",
        "started_at": utc_now_iso(),
        "inputs": {
            "smpl": str(
                input_smpl_pkl
                if tissue_model == "hit"
                else input_smpl_npz
            ),
            "opensim": str(input_osim),
        },
        "settings": {
            "gender": gender,
            "mass_kg": mass,
            "tissue_model": tissue_model,
            "hit_device": HIT_DEVICE,
            "skel_device": SKEL_DEVICE,
            "use_blender_for_bsip": env_flag(
                "USE_BLENDER_FOR_BSIP",
                True,
            ),
            "raw_bsip_allowed_fallback_segments": sorted(
                ALLOWED_RAW_BSIP_FALLBACK_SEGMENTS
            ),
            "opensim_model_default_segments": sorted(
                MODEL_DEFAULT_SEGMENTS
            ),
        },
        "steps": [],
        "outputs": {},
    }
    write_json_log(paths["outputs"], processing_log)

    try:
        height_scale_factor = float(
            status.get(
                "height_scale_factor",
                1.0,
            )
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Invalid height_scale_factor in job status."
        ) from error

    processing_log["settings"][
        "height_scale_factor"
    ] = height_scale_factor

    # Geometry preparation depends on the selected tissue model.
    #
    # HIT uses the SMPL surface reconstructed together with HIT tissues.
    # SOMA and no-internal-tissue preserve the normalized input SMPL
    # geometry directly and therefore do not require HIT inference.
    normalized_hit_dir = None

    if tissue_model == "hit":
        add_step(
            job_id,
            status,
            "Running HIT tissue estimation",
            15,
        )

        raw_hit_out = run_hit(
            input_smpl_pkl,
            paths,
            gender,
        )

        add_step(job_id, status, "HIT tissue estimation finished", 28)

        processing_log["steps"].append(
            "HIT tissue estimation completed"
        )

        write_json_log(
            paths["outputs"],
            processing_log,
        )

        hit_out_for_downstream = raw_hit_out

        if not np.isclose(
            height_scale_factor,
            1.0,
        ):
            add_step(
                job_id,
                status,
                "Applying measured-height calibration",
                22,
            )

            hit_out_for_downstream = scale_hit_outputs(
                raw_hit_out,
                paths,
                height_scale_factor,
            )

            processing_log["steps"].append(
                "Measured-height calibration applied "
                "to SMPL and HIT tissue meshes"
            )

            write_json_log(
                paths["outputs"],
                processing_log,
            )

        normalized_hit_dir = normalize_hit_outputs(
            hit_out_for_downstream,
            paths,
            gender,
        )

        add_step(
            job_id,
            status,
            "Exporting HIT-fitted SMPL surface",
            35,
        )

        export_smpl_surface(
            hit_out_for_downstream,
            paths,
        )

        processing_log["steps"].append(
            "HIT-fitted SMPL geometry prepared"
        )

    else:
        add_step(
            job_id,
            status,
            "Preparing direct SMPL geometry",
            15,
        )

        add_step(
            job_id,
            status,
            (
                "Exporting SMPL surface"
                if np.isclose(height_scale_factor, 1.0)
                else "Exporting SMPL surface scaled to the measured height "
                     f"(x{height_scale_factor:.3f})"
            ),
            35,
        )

        export_smpl_surface_direct(
            input_smpl_npz,
            paths,
            scale_factor=height_scale_factor,
        )

        processing_log["steps"].append(
            "Direct normalized SMPL geometry preserved "
            "for downstream processing"
        )

        if not np.isclose(
            height_scale_factor,
            1.0,
        ):
            processing_log["steps"].append(
                "Measured-height calibration applied "
                "directly to SMPL geometry"
            )

    write_json_log(
        paths["outputs"],
        processing_log,
    )

    add_step(
        job_id,
        status,
        "Re-fitting SKEL to the fitted SMPL surface",
        45,
    )
    run_skel_refit(
        scan_surface=paths["smpl_surface"],
        reference_smpl=paths["smpl_surface"],
        paths=paths,
        gender=gender,
    )
    add_step(job_id, status, "SKEL fit finished", 50)

    add_step(
        job_id,
        status,
        "Validating SMPL and SKEL alignment",
        53,
    )
    alignment_scene, alignment_report = create_alignment_visualization(paths)
    processing_log["steps"].append(
        "SKEL re-fit and SMPL-SKEL alignment validation completed"
    )
    processing_log["outputs"]["alignment_scene"] = str(alignment_scene)
    processing_log["outputs"]["alignment_report"] = str(
        paths["alignment_report"]
    )
    processing_log["alignment"] = alignment_report
    write_json_log(paths["outputs"], processing_log)

    add_step(job_id, status, "Preparing SIPP folder structure", 58)
    normalize_smpl_and_skel_outputs(
        paths,
        smpl_surface=paths["smpl_surface"],
    )
    processing_log["steps"].append(
        "SIPP body-model compatibility structure prepared"
    )
    write_json_log(paths["outputs"], processing_log)


    if tissue_model == "soma":
        add_step(
            job_id,
            status,
            "Neutralising the SKEL pose and registering the SOMA S1 "
            "anatomy (skin, muscle, skeleton)",
            64,
        )

        prepare_soma_anatomy(
            paths=paths,
            gender=gender,
        )

        processing_log["steps"].append(
            "SOMA anatomical template registered "
            "to participant SKEL joints"
        )

        write_json_log(
            paths["outputs"],
            processing_log,
        )

    add_step(
        job_id,
        status,
        {
            "hit": "Segmenting HIT tissue meshes and estimating body "
                   "segment inertial parameters",
            "soma": "Segmenting skin, muscle and skeleton and estimating "
                    "body segment inertial parameters",
        }.get(
            tissue_model,
            "Segmenting the body surface and estimating body segment "
            "inertial parameters",
        ),
        68,
    )
    # Arm BSIPs always come from the participant hull; the generic
    # OpenSim arms are never substituted.
    sam3d_derived = (
        str(status.get("mode", "")).strip().upper()
        == "PICTURE_OPENSIM"
        or bool(status.get("sam3d_derived", False))
    )

    use_hull_arms = True

    processing_log["sam3d_derived"] = sam3d_derived

    bsip_pickle, raw_bsip_csv = run_estimate_bsip(
        paths,
        gender=gender,
        mass=mass,
        tissue_model=tissue_model,
    )
    add_step(job_id, status, "Segment inertial parameters estimated", 76)

    if tissue_model == "soma" and use_hull_arms:
        add_step(
            job_id,
            status,
            "Estimating participant hull-arm inertial parameters",
            77,
        )

        hull_unscaled_pickle = (
            paths["bsip"]
            / "SMPL_body_loose_unscaled.pkl"
        )

        hull_aux_csv = (
            paths["bsip"]
            / "SMPL_body_loose_aux.csv"
        )

        run_estimate_bsip(
            paths,
            gender=gender,
            mass=mass,
            tissue_model="smpl",
            raw_csv_override=hull_aux_csv,
            publish_raw_output=False,
            unscaled_pickle=hull_unscaled_pickle,
        )

        add_step(
            job_id,
            status,
            "Merging SOMA segments with the participant hull arms",
            79,
        )
        soma_arm_merge = merge_soma_with_hull_arms(
            soma_unscaled_csv=(
                paths["bsip"]
                / "soma_density_raw.csv"
            ),
            hull_unscaled_pickle=(
                hull_unscaled_pickle
            ),
            target_mass=mass,
            output_pickle=bsip_pickle,
            output_csv=raw_bsip_csv,
        )

        # Publish the merged, normalized BSIPs rather than
        # the original 10-row SOMA-only CSV.
        shutil.copy2(
            raw_bsip_csv,
            paths["raw_bsip_output_csv"],
        )

        processing_log[
            "soma_hull_arm_merge"
        ] = soma_arm_merge

        processing_log["steps"].append(
            "SOMA tissue BSIPs merged with "
            "participant-specific hull arm BSIPs "
            "before a single body-mass normalization"
        )

        write_json_log(
            paths["outputs"],
            processing_log,
        )

    add_step(
        job_id,
        status,
        "Validating BSIP mass, centre of mass, and inertia",
        81,
    )
    bsip_validation = validate_bsip_output(
        raw_bsip_csv,
        expected_mass=mass,
        validation_path=paths["bsip_validation"],
    )
    processing_log["steps"].append(
        "BSIP estimation and fallback-aware validation completed"
    )
    processing_log["outputs"]["raw_bsip_pickle"] = str(bsip_pickle)
    processing_log["outputs"]["raw_bsip_csv"] = str(
        paths["raw_bsip_output_csv"]
    )
    processing_log["outputs"]["bsip_validation"] = str(
        paths["bsip_validation"]
    )
    processing_log["bsip_validation"] = bsip_validation
    write_json_log(paths["outputs"], processing_log)

    # use_hull_arms was determined before BSIP estimation so
    # Picture+SOMA could merge the participant hull arms first.

    processing_log["arms_from_hull"] = use_hull_arms
    processing_log["arm_axis_correction"] = use_hull_arms
    write_json_log(paths["outputs"], processing_log)

    add_step(job_id, status, "Writing BSIPs into OpenSim model", 89)
    write_bsip_to_opensim(
        input_osim=input_osim,
        raw_bsip_csv=raw_bsip_csv,
        output_osim=output_osim,
        personalized_bsip_csv=paths["personalized_bsip_csv"],
        validation_json=paths["opensim_validation"],
        expected_mass=mass,
        log_file=paths["log"],
        arms_from_hull=use_hull_arms,
    )

    if not output_osim.exists():
        raise FileNotFoundError(
            f"Personalized OpenSim model was not created: {output_osim}"
        )

    add_step(job_id, status, "Copying final meshes", 93)

    if tissue_model == "hit":
        if normalized_hit_dir is None:
            raise RuntimeError(
                "HIT output directory was not created."
            )

        copy_final_mesh_artifacts(
            paths,
            normalized_hit_dir,
        )

    else:
        paths["meshes_outputs"].mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            paths["smpl_surface"],
            paths["meshes_outputs"]
            / "smpl_surface.obj",
        )

        shutil.copy2(
            paths["skel_surface"],
            paths["meshes_outputs"]
            / "skel_surface.obj",
        )

    processing_log["opensim_validation"] = json.loads(
        paths["opensim_validation"].read_text(encoding="utf-8")
    )
    processing_log["steps"].append(
        "Personalized OpenSim model written and validated"
    )
    processing_log["outputs"].update(
        {
            "opensim_model": str(output_osim),
            "personalized_bsip": str(paths["personalized_bsip_csv"]),
            "opensim_validation": str(paths["opensim_validation"]),
            "meshes": str(paths["meshes_outputs"]),
        }
    )
    write_json_log(paths["outputs"], processing_log)

    add_step(job_id, status, "Creating result package", 96)
    if callable(create_placeholder_step_images):
        create_placeholder_step_images(paths["outputs"])

    # Record the known package name before zipping so the copy of the log
    # inside the archive already contains the completed result metadata.
    processing_log["steps"].append("Result package created")
    processing_log["outputs"]["package"] = "result_package.zip"
    processing_log["finished_at"] = utc_now_iso()
    processing_log["status"] = "completed"
    write_json_log(paths["outputs"], processing_log)

    package_path = create_package(paths["outputs"])
    if not Path(package_path).exists():
        raise FileNotFoundError(f"Result package was not created: {package_path}")

    status = read_status(job_id)
    status["status"] = "completed"
    status["progress"] = 100
    status["current_step"] = "Real SMPL + OpenSim SIPP processing completed"
    status.setdefault("steps", []).append("Personalised OpenSim model completed")
    status.pop("error", None)
    status["outputs"] = {
        "model": "personalized_model.osim",
        "log": "processing_log.json",
        "package": "result_package.zip",
        "command_log": "real_sipp_command.log",
        "alignment": "alignment/smpl_skel_alignment.glb",
        "alignment_report": "alignment/alignment_report.json",
        "raw_bsip": "raw_bsip_values.csv",
        "personalized_bsip": "personalized_bsip.csv",
        "bsip_validation": "bsip_validation.json",
        "opensim_validation": "opensim_validation.json",
    }
    write_status(job_id, status)
