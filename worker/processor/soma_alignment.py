from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


LOWER_SOURCE_JOINTS = [
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
]

LOWER_TARGET_JOINTS = [
    "femur_r",
    "tibia_r",
    "talus_r",
    "toes_r",
    "femur_l",
    "tibia_l",
    "talus_l",
    "toes_l",
]

TRUNK_SOURCE_JOINTS = [
    "Hips",
    "Spine1",
    "Neck",
    "Head",
    "LeftArm",
    "RightArm",
]

SOMA_TISSUE_SOURCES = {
    "skin": "layers/tpose/skin_layer_tpose_modified.obj",
    "muscle": "layers/tpose/musc_mesh-S1-TPose.obj",
    "skeleton": "layers/tpose/skel_mesh-S1-TPose.obj",
}


def _select_points(
    points: np.ndarray,
    names: Sequence[str],
    wanted: Sequence[str],
) -> np.ndarray:
    name_to_index = {str(name): i for i, name in enumerate(names)}

    missing = [name for name in wanted if name not in name_to_index]
    if missing:
        raise ValueError(f"Missing joints: {missing}")

    return np.asarray(
        [points[name_to_index[name]] for name in wanted],
        dtype=float,
    )


def _similarity_fit(
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit:
        target ~= scale * (R @ source) + translation

    R is stored using the same column-vector convention as the
    Week 11 SOMA regional_transforms.npz files.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)

    if source.shape != target.shape:
        raise ValueError(
            f"Source/target shape mismatch: "
            f"{source.shape} versus {target.shape}"
        )

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    source_centered = source - source_mean
    target_centered = target - target_mean

    U, singular_values, Vt = np.linalg.svd(
        source_centered.T @ target_centered
    )

    correction = np.ones(3)
    if np.linalg.det(U @ Vt) < 0:
        correction[-1] = -1.0

    row_rotation = U @ np.diag(correction) @ Vt

    denominator = float(np.sum(source_centered**2))
    if denominator <= 0:
        raise ValueError("Degenerate SOMA registration landmarks.")

    scale = float(
        np.sum(singular_values * correction) / denominator
    )

    translation = (
        target_mean
        - scale * (source_mean @ row_rotation)
    )

    # Stored/application convention:
    # y = scale * (R @ x) + t
    rotation = row_rotation.T

    predicted = (
        scale * (rotation @ source.T)
    ).T + translation

    errors = np.linalg.norm(predicted - target, axis=1)

    return scale, rotation, translation, errors


def _transform_obj(
    source: Path,
    destination: Path,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> None:
    """
    Transform OBJ vertex positions while preserving faces/materials.

    Vertex normals are rotated as well.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    output_lines: list[str] = []

    with source.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.rstrip("\n").split()

                point = np.array(
                    [float(parts[1]), float(parts[2]), float(parts[3])],
                    dtype=float,
                )

                transformed = (
                    scale * (rotation @ point)
                    + translation
                )

                suffix = ""
                if len(parts) > 4:
                    suffix = " " + " ".join(parts[4:])

                output_lines.append(
                    "v "
                    f"{transformed[0]:.10f} "
                    f"{transformed[1]:.10f} "
                    f"{transformed[2]:.10f}"
                    f"{suffix}\n"
                )

            elif line.startswith("vn "):
                parts = line.rstrip("\n").split()

                normal = np.array(
                    [float(parts[1]), float(parts[2]), float(parts[3])],
                    dtype=float,
                )

                transformed = rotation @ normal
                norm = float(np.linalg.norm(transformed))

                if norm > 0:
                    transformed /= norm

                output_lines.append(
                    "vn "
                    f"{transformed[0]:.10f} "
                    f"{transformed[1]:.10f} "
                    f"{transformed[2]:.10f}\n"
                )

            else:
                output_lines.append(line)

    destination.write_text(
        "".join(output_lines),
        encoding="utf-8",
    )


def align_soma_to_participant(
    participant_joints: np.ndarray,
    participant_joint_names: Sequence[str],
    soma_s1_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    """
    Align the fixed SOMA S1 T-pose anatomy to participant SKEL joints.

    Reproduces the Week 11 regional-registration workflow:
      - lower-body similarity registration
      - trunk similarity registration
      - S1 skin/muscle/skeleton transformed independently
        with the two regional transforms
    """
    soma_s1_root = Path(soma_s1_root)
    output_dir = Path(output_dir)

    participant_joints = np.asarray(
        participant_joints,
        dtype=float,
    ).reshape(24, 3)

    participant_joint_names = [
        str(name) for name in participant_joint_names
    ]

    canonical_path = soma_s1_root / "canonical.npz"
    rest_path = soma_s1_root / "shot_001.npz"

    if not canonical_path.exists():
        raise FileNotFoundError(canonical_path)

    if not rest_path.exists():
        raise FileNotFoundError(rest_path)

    canonical = np.load(canonical_path, allow_pickle=True)
    rest = np.load(rest_path, allow_pickle=True)

    source_names = [
        str(name) for name in canonical["joint_names"]
    ]
    source_joints = np.asarray(
        rest["j_rest"],
        dtype=float,
    ).reshape(24, 3)

    # ---------------------------------------------------------
    # Lower-body registration
    # ---------------------------------------------------------

    lower_source = _select_points(
        source_joints,
        source_names,
        LOWER_SOURCE_JOINTS,
    )

    lower_target = _select_points(
        participant_joints,
        participant_joint_names,
        LOWER_TARGET_JOINTS,
    )

    (
        lower_scale,
        lower_rotation,
        lower_translation,
        lower_errors,
    ) = _similarity_fit(
        lower_source,
        lower_target,
    )

    # ---------------------------------------------------------
    # Trunk registration
    #
    # Week 11 landmark mapping:
    # Hips -> midpoint of participant femur origins
    # ---------------------------------------------------------

    trunk_source = _select_points(
        source_joints,
        source_names,
        TRUNK_SOURCE_JOINTS,
    )

    targets = {
        name: participant_joints[
            participant_joint_names.index(name)
        ]
        for name in [
            "femur_r",
            "femur_l",
            "lumbar_body",
            "thorax",
            "head",
            "humerus_l",
            "humerus_r",
        ]
    }

    femur_midpoint = 0.5 * (
        targets["femur_r"]
        + targets["femur_l"]
    )

    trunk_target = np.asarray(
        [
            femur_midpoint,
            targets["lumbar_body"],
            targets["thorax"],
            targets["head"],
            targets["humerus_l"],
            targets["humerus_r"],
        ],
        dtype=float,
    )

    (
        trunk_scale,
        trunk_rotation,
        trunk_translation,
        trunk_errors,
    ) = _similarity_fit(
        trunk_source,
        trunk_target,
    )

    # ---------------------------------------------------------
    # Save transforms
    # ---------------------------------------------------------

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir = output_dir / "aligned"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    transform_path = output_dir / "regional_transforms.npz"

    np.savez(
        transform_path,
        lower_scale=np.array(lower_scale),
        lower_R=lower_rotation,
        lower_t=lower_translation,
        lower_errors=lower_errors,
        trunk_scale=np.array(trunk_scale),
        trunk_R=trunk_rotation,
        trunk_t=trunk_translation,
        trunk_errors=trunk_errors,
    )

    # ---------------------------------------------------------
    # Transform fixed SOMA S1 anatomy
    # ---------------------------------------------------------

    for tissue, relative_path in SOMA_TISSUE_SOURCES.items():
        source = soma_s1_root / relative_path

        if not source.exists():
            raise FileNotFoundError(source)

        _transform_obj(
            source,
            aligned_dir / f"{tissue}_lower.obj",
            lower_scale,
            lower_rotation,
            lower_translation,
        )

        _transform_obj(
            source,
            aligned_dir / f"{tissue}_trunk.obj",
            trunk_scale,
            trunk_rotation,
            trunk_translation,
        )

    return {
        "aligned_dir": aligned_dir,
        "regional_transforms": transform_path,
        "lower_scale": lower_scale,
        "lower_errors": lower_errors,
        "trunk_scale": trunk_scale,
        "trunk_errors": trunk_errors,
    }
