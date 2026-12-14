import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import trimesh


REFERENCE_DIR = Path(
    os.getenv("REFERENCE_DIR", "/data/reference")
).resolve()

if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

SOMA_BODY_REGIONS = {
    "toes_r": "lower",
    "calcn_r": "lower",
    "tibia_r": "lower",
    "femur_r": "lower",
    "pelvis": "trunk",
    "lumbar_body": "trunk",
    "toes_l": "lower",
    "calcn_l": "lower",
    "tibia_l": "lower",
    "femur_l": "lower",
}

SOMA_TISSUES = {
    "skin": ("skin", True),
    "musc": ("muscle", True),
    "skel": ("skeleton", False),
}


def _load_soma_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(
        path,
        process=False,
        force="mesh",
    )

    mesh.merge_vertices(
        merge_tex=True,
        merge_norm=True,
    )
    mesh.remove_unreferenced_vertices()

    return mesh


def _export_unscaled_csv(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:
    rows = []

    for _, row in dataframe.iterrows():
        com = np.asarray(
            row["mass_center"],
            dtype=float,
        ).reshape(3)

        inertia = np.asarray(
            row["inertia"],
            dtype=float,
        ).reshape(3, 3)

        rows.append({
            "segment": str(row["segment"]),
            "mass_kg_raw": float(row["mass"]),
            "com_x_m": com[0],
            "com_y_m": com[1],
            "com_z_m": com[2],
            "Ixx_kg_m2_raw": inertia[0, 0],
            "Iyy_kg_m2_raw": inertia[1, 1],
            "Izz_kg_m2_raw": inertia[2, 2],
            "Ixy_kg_m2_raw": inertia[0, 1],
            "Ixz_kg_m2_raw": inertia[0, 2],
            "Iyz_kg_m2_raw": inertia[1, 2],
        })

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def estimate_soma_bsip(
    soma_dir: Path,
    skel_npz: Path,
    gender: str,
    mass: float,
    output_pickle: Path,
    unscaled_csv: Path,
) -> tuple[Path, Path]:
    # Blender-dependent modules are imported lazily because
    # src.bodyscan.segment imports bpy.
    from src.bodyscan import (
        bsip_utils,
        mesh_utils,
        orientations,
        segment,
    )

    soma_dir = Path(soma_dir)
    skel_npz = Path(skel_npz)

    aligned = soma_dir / "aligned"

    if not skel_npz.is_file():
        raise FileNotFoundError(
            f"SKEL input not found: {skel_npz}"
        )

    skel_result = mesh_utils.get_skel_output(
        str(skel_npz),
        gender,
    )

    joints = np.asarray(
        skel_result["joints"],
        dtype=float,
    ).reshape(24, 3)

    result_meshes = {
        "skin": {},
        "musc": {},
        "skel": {},
    }

    print("===== CUTTING SOMA ANATOMY =====")

    for body, region in SOMA_BODY_REGIONS.items():
        print()
        print(body, "->", region)

        for key, (
            filename_prefix,
            try_fix,
        ) in SOMA_TISSUES.items():

            source_path = (
                aligned
                / f"{filename_prefix}_{region}.obj"
            )

            if not source_path.is_file():
                raise FileNotFoundError(
                    f"SOMA mesh missing: {source_path}"
                )

            # Reload for every body, matching the original
            # Week-11 segmentation procedure.
            source = _load_soma_mesh(
                source_path
            )

            cut = segment.cut_segment(
                body,
                [source],
                joints,
                try_fix=try_fix,
                mesh_name=filename_prefix,
            )

            if cut is False or cut is None:
                raise RuntimeError(
                    f"SOMA {key} segmentation failed "
                    f"for {body}"
                )

            result_meshes[key][body] = cut

            print(
                f"  {key:5s}",
                f"volume={float(cut.volume):.12g}",
            )

    body_orientations = (
        orientations.get_bone_orientation(
            skel_result["pose"]
        )
    )

    args = SimpleNamespace(
        pipeline="SOMA",
        use_skel=False,
    )

    bsips = bsip_utils.estimate_bsip(
        result_meshes,
        body_orientations,
        joints,
        args,
    )

    # Preserve the density-derived result for exact
    # comparison with the Week-11 SOMA benchmark.
    _export_unscaled_csv(
        bsips,
        unscaled_csv,
    )

    total_mass = float(
        np.sum(bsips["mass"])
    )

    if (
        not np.isfinite(total_mass)
        or total_mass <= 0
    ):
        raise ValueError(
            f"Invalid raw SOMA mass: {total_mass}"
        )

    print()
    print(
        "Raw SOMA mass:",
        total_mass,
        "kg",
    )
    print(
        "Normalizing to:",
        mass,
        "kg",
    )

    scale = float(mass) / total_mass

    bsips["mass"] = (
        bsips["mass"] * scale
    )

    bsips["inertia"] = (
        bsips["inertia"].apply(
            lambda value:
            np.asarray(value) * scale
        )
    )

    output_pickle.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    bsips.to_pickle(
        output_pickle
    )

    print(
        "SOMA BSIP pickle:",
        output_pickle,
    )

    return output_pickle, unscaled_csv
