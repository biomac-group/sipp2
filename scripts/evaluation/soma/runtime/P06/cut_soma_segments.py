import sys
from pathlib import Path
import csv
import shutil

# Same paths used by production SIPP Blender execution
extra_paths = [
    "/app/blender_site",
    "/data/reference",
    "/data/reference/HIT",
    "/data/reference/SKEL",
    "/data/reference/SMPL-Fitting",
    "/app/vendor",
    "/app",
]

for path in reversed(extra_paths):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import trimesh

from src.bodyscan import segment


ROOT = Path("/data/jobs/soma_eval_all/P06")
ALIGNED = ROOT / "aligned"
OUT = ROOT / "segments"

if OUT.exists():
    shutil.rmtree(OUT)

OUT.mkdir(parents=True)


# --------------------------------------------------
# P06 SKEL joints
# --------------------------------------------------
ref = np.load(
    ROOT / "p06_skel_neutral.npz",
    allow_pickle=True,
)

joints = np.asarray(ref["joints"], dtype=float).reshape(24, 3)

print("===== P06 JOINTS =====")
print("shape:", joints.shape)


# --------------------------------------------------
# Registration choice per OpenSim/SIPP segment
# --------------------------------------------------
lower_bodies = [
    "toes_r",
    "calcn_r",
    "tibia_r",
    "femur_r",
    "toes_l",
    "calcn_l",
    "tibia_l",
    "femur_l",
]

trunk_bodies = [
    "pelvis",
    "lumbar_body",
]

tissues = [
    "skin",
    "muscle",
    "skeleton",
]


rows = []


def load_mesh(tissue, region):

    path = ALIGNED / f"{tissue}_{region}.obj"

    mesh = trimesh.load(
        path,
        process=False,
        force="mesh",
    )

    # Ensure SOMA aggregate OBJ topology is reconstructed
    mesh.merge_vertices(
        merge_tex=True,
        merge_norm=True,
    )
    mesh.remove_unreferenced_vertices()

    return mesh


print("\n===== CUTTING SOMA ANATOMY WITH P06 SIPP PLANES =====")


for body in lower_bodies + trunk_bodies:

    region = "lower" if body in lower_bodies else "trunk"

    print("\n" + "=" * 70)
    print(body, "using", region, "registration")
    print("=" * 70)

    body_dir = OUT / body
    body_dir.mkdir(parents=True, exist_ok=True)

    for tissue in tissues:

        source = load_mesh(tissue, region)

        try_fix = tissue != "skeleton"

        print(
            f"\n{body:12s} {tissue:10s}",
            "source V=",
            float(source.volume),
        )

        cut = segment.cut_segment(
            body,
            [source],
            joints,
            try_fix=try_fix,
            mesh_name=tissue,
        )

        if cut is False or cut is None:
            print("  RESULT: EMPTY")

            rows.append({
                "body": body,
                "region": region,
                "tissue": tissue,
                "status": "EMPTY",
                "volume_m3": 0.0,
                "watertight": False,
                "vertices": 0,
                "faces": 0,
            })

            continue

        volume = float(cut.volume)

        dst = body_dir / f"{tissue}.obj"
        cut.export(dst)

        print("  volume     :", volume)
        print("  watertight :", cut.is_watertight)
        print("  vertices   :", len(cut.vertices))
        print("  faces      :", len(cut.faces))
        print("  saved      :", dst)

        rows.append({
            "body": body,
            "region": region,
            "tissue": tissue,
            "status": "OK",
            "volume_m3": volume,
            "watertight": bool(cut.is_watertight),
            "vertices": len(cut.vertices),
            "faces": len(cut.faces),
        })


report = ROOT / "segment_audit.csv"

with report.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "body",
            "region",
            "tissue",
            "status",
            "volume_m3",
            "watertight",
            "vertices",
            "faces",
        ],
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n===== SEGMENTATION COMPLETE =====")
print("Report:", report)

print("\n===== SUMMARY =====")

for row in rows:
    print(
        f"{row['body']:12s} "
        f"{row['tissue']:10s} "
        f"{row['status']:6s} "
        f"V={row['volume_m3']:.8f} "
        f"watertight={row['watertight']}"
    )
