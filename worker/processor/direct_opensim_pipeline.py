from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np


REFERENCE_ROOT = Path(
    os.getenv("REFERENCE_DIR", "/data/reference")
)

REFERENCE_OSIM = Path(
    os.getenv(
        "REFERENCE_OSIM",
        str(
            REFERENCE_ROOT
            / "data/resources/unscaled_generic.osim"
        ),
    )
)

SCALE_SETUP = (
    REFERENCE_ROOT
    / "scripts/smpl_generic/setup_scale.xml"
)

SMPL_FACES = (
    REFERENCE_ROOT
    / "data/resources/smpl_faces.npy"
)

OPENSIM_PYTHON = os.getenv(
    "OPENSIM_PYTHON",
    "/opt/opensim-env/bin/python",
)


SCALE_MARKER_ALIASES = {
    "LPSIS": "LPSI",
    "RPSIS": "RPSI",
    "R.ASIS": "RASI",
    "L.ASIS": "LASI",
    "R.Knee.Lat": "RKNE",
    "L.Knee.Lat": "LKNE",
    "R.Ankle.Lat": "RANK",
    "L.Ankle.Lat": "LANK",
    "R.Heel": "RHEE",
    "L.Heel": "LHEE",
    "R.Toe.Tip": "RTOE",
    "L.Toe.Tip": "LTOE",
}


def build_direct_scale_setup(
    work_dir: Path,
) -> Path:
    text = SCALE_SETUP.read_text()

    for source, target in (
        SCALE_MARKER_ALIASES.items()
    ):
        text = text.replace(
            source,
            target,
        )

    output = (
        work_dir
        / "setup_scale_direct.xml"
    )

    output.write_text(text)

    return output


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot load module: {path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _find_landmarks_module() -> Path:
    candidates = [
        REFERENCE_ROOT / "landmarks.py",
        REFERENCE_ROOT
        / "scripts/smpl_generic/landmarks.py",
    ]

    for path in candidates:
        if path.exists():
            return path

    for path in REFERENCE_ROOT.rglob(
        "landmarks.py"
    ):
        try:
            text = path.read_text(
                errors="ignore"
            )
        except Exception:
            continue

        if "SMPL_INDEX_LANDMARKS" in text:
            return path

    raise FileNotFoundError(
        "Could not find landmarks.py containing "
        "SMPL_INDEX_LANDMARKS"
    )


def load_marker_indices() -> dict[str, int]:
    mapping_path = (
        REFERENCE_ROOT
        / "scripts/smpl_generic/"
        "vicon_smpl_mapping.py"
    )

    if not mapping_path.exists():
        raise FileNotFoundError(mapping_path)

    mapping = _load_module(
        mapping_path,
        "direct_vicon_smpl_mapping",
    )

    landmarks_path = (
        _find_landmarks_module()
    )

    landmarks = _load_module(
        landmarks_path,
        "direct_smpl_landmarks",
    )

    smpl_landmarks = (
        landmarks.SMPL_INDEX_LANDMARKS
    )

    marker_indices: dict[str, int] = {}

    for marker, landmark_name in (
        mapping.marker_to_smpl.items()
    ):
        if landmark_name not in smpl_landmarks:
            continue

        marker_indices[marker] = int(
            smpl_landmarks[landmark_name]
        )

    if not marker_indices:
        raise RuntimeError(
            "No SMPL/OpenSim marker mappings found"
        )

    return marker_indices



def _to_numpy(value):
    """Convert numpy / torch / list-like values safely to numpy."""
    if value is None:
        return None

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()

    return np.asarray(value)


def _first_value(data: dict, *names):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return None


def _load_smpl_pickle(path: Path) -> dict:
    import pickle

    with path.open("rb") as handle:
        try:
            data = pickle.load(handle)
        except UnicodeDecodeError:
            handle.seek(0)
            data = pickle.load(handle, encoding="latin1")

    if isinstance(data, dict):
        return data

    if hasattr(data, "__dict__"):
        return vars(data)

    raise ValueError(
        "SMPL .pkl must contain a dictionary or object with SMPL parameters."
    )


def _reconstruct_smpl_vertices(
    data: dict,
    gender: str,
) -> np.ndarray:
    """
    Reconstruct a standard 6890-vertex SMPL mesh from parameter-only PKL.

    Supported forms:
      betas + body_pose + global_orient + transl
      betas + pose + trans

    pose may contain the full 72 SMPL axis-angle parameters.
    """
    import torch
    import smplx

    gender = str(gender or "").strip().lower()

    if gender not in {"female", "male"}:
        raise ValueError(
            "Gender is required to reconstruct a parameter-only SMPL .pkl."
        )

    betas = _first_value(
        data,
        "betas",
        "beta",
        "shape",
        "shapes",
    )

    if betas is None:
        raise ValueError(
            "SMPL .pkl does not contain shape parameters "
            "(expected 'betas')."
        )

    betas = _to_numpy(betas).astype(np.float32).reshape(-1)

    # Standard SMPL model in this project uses 10 shape coefficients.
    if betas.size < 10:
        betas = np.pad(
            betas,
            (0, 10 - betas.size),
            mode="constant",
        )

    betas = betas[:10].reshape(1, 10)

    full_pose = _first_value(
        data,
        "pose",
        "poses",
        "smpl_pose",
    )

    if full_pose is not None:
        full_pose = (
            _to_numpy(full_pose)
            .astype(np.float32)
            .reshape(-1)
        )

        if full_pose.size == 66:
            # Root (3) + SMPL-X-style body pose (63).
            global_orient = full_pose[:3].reshape(1, 3)

            body_pose = np.concatenate(
                [
                    full_pose[3:66],
                    np.zeros(6, dtype=np.float32),
                ]
            ).reshape(1, 69)

            print(
                "Converted 66-value full pose to standard "
                "72-value SMPL convention with neutral hand joints."
            )

        elif full_pose.size >= 72:
            global_orient = full_pose[:3].reshape(1, 3)
            body_pose = full_pose[3:72].reshape(1, 69)

        else:
            raise ValueError(
                "Unsupported SMPL full pose size: "
                f"{full_pose.size}. Expected 66 or 72 values."
            )

    else:
        global_orient = _first_value(
            data,
            "global_orient",
            "global_orientation",
            "root_orient",
            "root_orientation",
        )

        body_pose = _first_value(
            data,
            "body_pose",
            "bodypose",
        )

        if global_orient is None:
            global_orient = np.zeros(
                (1, 3),
                dtype=np.float32,
            )
        else:
            global_orient = (
                _to_numpy(global_orient)
                .astype(np.float32)
                .reshape(-1)[:3]
                .reshape(1, 3)
            )

        if body_pose is None:
            body_pose = np.zeros(
                (1, 69),
                dtype=np.float32,
            )
        else:
            body_pose = (
                _to_numpy(body_pose)
                .astype(np.float32)
                .reshape(-1)
            )

            if body_pose.size == 72:
                # Complete standard SMPL pose:
                # root orientation + 69 body-pose values.
                global_orient = body_pose[:3].reshape(1, 3)
                body_pose = body_pose[3:72]

            elif body_pose.size == 66:
                # SMPL-X-style complete pose:
                # root orientation + 63 body-pose values.
                global_orient = body_pose[:3].reshape(1, 3)
                body_pose = body_pose[3:66]

            if body_pose.size == 63:
                # SMPL-X uses 21 body joints (63 values), while standard
                # SMPL expects 23 body joints (69 values). The final two
                # SMPL joints correspond to left/right hand rotations.
                # For body-shape/OpenSim scaling they can remain neutral.
                body_pose = np.concatenate(
                    [
                        body_pose,
                        np.zeros(6, dtype=np.float32),
                    ]
                )

                print(
                    "Converted 63-value SMPL-X-style body_pose "
                    "to 69-value SMPL body_pose by setting "
                    "left/right hand rotations to zero."
                )

            if body_pose.size != 69:
                raise ValueError(
                    "Unsupported SMPL body_pose size: "
                    f"{body_pose.size}. Expected 63 or 69 values."
                )

            body_pose = body_pose.reshape(1, 69)

    transl = _first_value(
        data,
        "transl",
        "trans",
        "translation",
    )

    if transl is None:
        transl = np.zeros(
            (1, 3),
            dtype=np.float32,
        )
    else:
        transl = (
            _to_numpy(transl)
            .astype(np.float32)
            .reshape(-1)[:3]
            .reshape(1, 3)
        )

    model_root = Path(
        os.getenv(
            "SMPL_FITTING_BODY_MODELS_DIR",
            "/data/reference/SMPL-Fitting/data/body_models",
        )
    )

    smpl_dir = (
        model_root
        if model_root.name.lower() == "smpl"
        else model_root / "smpl"
    )

    gender_upper = gender.upper()

    candidates = [
        smpl_dir / f"SMPL_{gender_upper}_chumpyfree.pkl",
        smpl_dir / f"SMPL_{gender_upper}.pkl",
    ]

    model_path = next(
        (candidate for candidate in candidates if candidate.exists()),
        None,
    )

    if model_path is None:
        raise FileNotFoundError(
            "Could not find the gender-specific SMPL model. Tried: "
            + ", ".join(str(x) for x in candidates)
        )

    model = smplx.SMPL(
        model_path=str(model_path),
    )

    with torch.no_grad():
        result = model(
            betas=torch.as_tensor(
                betas,
                dtype=torch.float32,
            ),
            body_pose=torch.as_tensor(
                body_pose,
                dtype=torch.float32,
            ),
            global_orient=torch.as_tensor(
                global_orient,
                dtype=torch.float32,
            ),
            transl=torch.as_tensor(
                transl,
                dtype=torch.float32,
            ),
        )

    vertices = (
        result.vertices[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    if vertices.shape != (6890, 3):
        raise ValueError(
            "Reconstructed SMPL mesh has unexpected shape "
            f"{vertices.shape}; expected (6890, 3)."
        )

    print(
        "Reconstructed SMPL vertices from parameter-only PKL:",
        model_path,
        vertices.shape,
    )

    return vertices


def load_vertices(
    path: Path,
    gender: str = "female",
) -> np.ndarray:
    path = Path(path)

    if path.suffix.lower() == ".npz":
        with np.load(
            path,
            allow_pickle=True,
        ) as data:
            if "vertices" not in data.files:
                raise ValueError(
                    "SMPL .npz does not contain 'vertices'."
                )

            vertices = np.asarray(
                data["vertices"],
                dtype=np.float64,
            )

    elif path.suffix.lower() == ".pkl":
        data = _load_smpl_pickle(path)

        raw_vertices = _first_value(
            data,
            "vertices",
            "verts",
            "v",
        )

        if raw_vertices is not None:
            vertices = np.asarray(
                _to_numpy(raw_vertices),
                dtype=np.float64,
            )
        else:
            # Parameter-only PKL -> reconstruct the body surface.
            vertices = _reconstruct_smpl_vertices(
                data,
                gender=gender,
            )

    else:
        raise ValueError(
            f"Unsupported SMPL input format: {path.suffix}"
        )

    # Remove optional batch/frame dimension.
    while vertices.ndim == 3 and vertices.shape[0] == 1:
        vertices = vertices[0]

    if vertices.shape != (6890, 3):
        raise ValueError(
            "Expected SMPL vertices with shape (6890, 3), "
            f"got {vertices.shape}."
        )

    if not np.isfinite(vertices).all():
        raise ValueError(
            "SMPL vertices contain NaN or infinity."
        )

    return vertices


def write_static_trc(
    vertices: np.ndarray,
    marker_indices: dict[str, int],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    valid = {
        marker: idx
        for marker, idx
        in marker_indices.items()
        if 0 <= idx < len(vertices)
    }

    if len(valid) < 5:
        raise RuntimeError(
            "Too few valid markers for "
            "OpenSim scaling"
        )

    with output_path.open("w") as f:
        f.write(
            "PathFileType\t4\t(X/Y/Z)\t"
            f"{output_path.name}\n"
        )

        f.write(
            "DataRate\tCameraRate\t"
            "NumFrames\tNumMarkers\t"
            "Units\tOrigDataRate\t"
            "OrigDataStartFrame\t"
            "OrigDataNumFrames\n"
        )

        f.write(
            f"100\t100\t10\t{len(valid)}\t"
            "mm\t100\t0\t10\n"
        )

        f.write("Frame#\tTime\t")

        for marker in valid:
            f.write(
                f"{marker}\t\t\t"
            )

        f.write("\n\t\t")

        for i, _marker in enumerate(
            valid,
            start=1,
        ):
            f.write(
                f"X{i}\tY{i}\tZ{i}\t"
            )

        f.write("\n")

        for frame in range(10):
            f.write(
                f"{frame + 1}\t"
                f"{frame / 100.0}\t"
            )

            for marker, idx in (
                valid.items()
            ):
                xyz = (
                    vertices[idx]
                    * 1000.0
                )

                f.write(
                    f"{xyz[0]:.8f}\t"
                    f"{xyz[1]:.8f}\t"
                    f"{xyz[2]:.8f}\t"
                )

            f.write("\n")


def write_hull_obj(
    vertices: np.ndarray,
    output_path: Path,
) -> None:
    if not SMPL_FACES.exists():
        return

    faces = np.load(
        SMPL_FACES,
        allow_pickle=True,
    )

    faces = np.asarray(
        faces,
        dtype=int,
    ).reshape(-1, 3)

    with output_path.open("w") as f:
        for x, y, z in vertices:
            f.write(
                f"v {x:.8f} "
                f"{y:.8f} "
                f"{z:.8f}\n"
            )

        for a, b, c in faces:
            f.write(
                f"f {a + 1} "
                f"{b + 1} "
                f"{c + 1}\n"
            )


def write_preview_svg(
    vertices: np.ndarray,
    marker_indices: dict[str, int],
    output_path: Path,
) -> None:
    # Quick visual QA:
    # SMPL hull in grey + scaling markers
    # in red. No scientific coordinates altered.

    pts = vertices[:, [0, 1]]

    stride = max(
        1,
        len(pts) // 1800,
    )

    cloud = pts[::stride]

    xmin, ymin = np.min(
        cloud,
        axis=0,
    )

    xmax, ymax = np.max(
        cloud,
        axis=0,
    )

    width = max(
        xmax - xmin,
        1e-6,
    )

    height = max(
        ymax - ymin,
        1e-6,
    )

    canvas_w = 500
    canvas_h = 650
    margin = 30

    scale = min(
        (canvas_w - 2 * margin) / width,
        (canvas_h - 2 * margin) / height,
    )

    def project(p):
        x = (
            margin
            + (p[0] - xmin) * scale
        )

        y = (
            canvas_h
            - margin
            - (p[1] - ymin) * scale
        )

        return x, y

    with output_path.open("w") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{canvas_w}" '
            f'height="{canvas_h}" '
            f'viewBox="0 0 {canvas_w} {canvas_h}">'
        )

        f.write(
            '<rect width="100%" height="100%" '
            'fill="white"/>'
        )

        for p in cloud:
            x, y = project(p)

            f.write(
                f'<circle cx="{x:.2f}" '
                f'cy="{y:.2f}" '
                'r="1.0" fill="#9e9e9e" '
                'opacity="0.40"/>'
            )

        for marker, idx in (
            marker_indices.items()
        ):
            if not 0 <= idx < len(vertices):
                continue

            x, y = project(
                vertices[idx, [0, 1]]
            )

            f.write(
                f'<circle cx="{x:.2f}" '
                f'cy="{y:.2f}" '
                'r="3.5" fill="#d32f2f" '
                'stroke="white" '
                'stroke-width="1"/>'
            )

        f.write(
            '<text x="16" y="24" '
            'font-family="Arial" '
            'font-size="14" '
            'font-weight="600">'
            'Body hull + OpenSim scaling markers'
            '</text>'
        )

        f.write("</svg>")


def run_opensim_scale(
    marker_trc: Path,
    subject_mass: float,
    output_model: Path,
    output_scale: Path,
    work_dir: Path,
) -> None:
    runtime_scale_setup = (
        build_direct_scale_setup(
            work_dir
        )
    )

    script_path = (
        work_dir
        / "run_opensim_scale.py"
    )

    script_path.write_text(
        f'''
import opensim

model = opensim.Model(
    {str(REFERENCE_OSIM)!r}
)

model.initSystem()

scale_tool = opensim.ScaleTool(
    {str(runtime_scale_setup)!r}
)

time_range = opensim.ArrayDouble()
time_range.append(0.0)
time_range.append(0.1)

mass = {float(subject_mass)!r}

scale_tool.setSubjectMass(mass)

model_scaler = (
    scale_tool.getModelScaler()
)

model_scaler.setApply(True)

model_scaler.setMarkerFileName(
    {str(marker_trc)!r}
)

model_scaler.setTimeRange(
    time_range
)

model_scaler.setOutputModelFileName(
    {str(output_model)!r}
)

model_scaler.setOutputScaleFileName(
    {str(output_scale)!r}
)

model_scaler.processModel(
    model,
    "",
    mass,
)

print("DIRECT_OPENSIM_SCALE_OK")
'''
    )

    log_path = (
        work_dir
        / "opensim_scale.log"
    )

    proc = subprocess.run(
        [
            OPENSIM_PYTHON,
            str(script_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    log_path.write_text(
        proc.stdout or ""
    )

    if proc.returncode != 0:
        raise RuntimeError(
            "OpenSim ScaleTool failed. "
            f"See {log_path}\n"
            f"{proc.stdout[-3000:]}"
        )

    if (
        not output_model.exists()
        or output_model.stat().st_size == 0
    ):
        raise RuntimeError(
            "ScaleTool finished but no "
            "scaled OpenSim model was produced"
        )


def scale_smpl_to_opensim(
    smpl_path: Path,
    subject_mass: float,
    output_dir: Path,
    gender: str = "female",
    on_step=None,
) -> dict[str, str]:
    """on_step(text, progress), if given, reports each stage to the job."""
    def step(text: str, progress: int) -> None:
        if on_step is not None:
            on_step(text, progress)

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    work_dir = (
        output_dir
        / "direct_scale"
    )

    work_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    vertices = load_vertices(
        Path(smpl_path),
        gender=gender,
    )

    marker_indices = (
        load_marker_indices()
    )

    marker_trc = (
        work_dir
        / "static.trc"
    )

    hull_obj = (
        output_dir
        / "body_hull.obj"
    )

    preview_svg = (
        output_dir
        / "direct_scaling_preview.svg"
    )

    output_model = (
        output_dir
        / "personalized_model.osim"
    )

    output_scale = (
        work_dir
        / "scale_factors.xml"
    )

    step("Placing anatomical markers on the body surface (static TRC)", 62)
    write_static_trc(
        vertices,
        marker_indices,
        marker_trc,
    )

    step("Writing body hull and marker preview", 66)
    write_hull_obj(
        vertices,
        hull_obj,
    )

    write_preview_svg(
        vertices,
        marker_indices,
        preview_svg,
    )

    step("Scaling the generic OpenSim model to the markers and body mass (ScaleTool)", 72)
    run_opensim_scale(
        marker_trc=marker_trc,
        subject_mass=float(
            subject_mass
        ),
        output_model=output_model,
        output_scale=output_scale,
        work_dir=work_dir,
    )

    return {
        "model": str(output_model),
        "marker_trc": str(marker_trc),
        "scale_factors": str(
            output_scale
        ),
        "body_hull": str(hull_obj),
        "preview": str(preview_svg),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smpl",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--mass",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    outputs = scale_smpl_to_opensim(
        smpl_path=args.smpl,
        subject_mass=args.mass,
        output_dir=args.output_dir,
    )

    for key, value in outputs.items():
        print(
            f"{key}: {value}"
        )


if __name__ == "__main__":
    main()
