import manifold3d
import numpy as np
import trimesh
from src.bodyscan import segment


def _to_manifold(mesh):
    """Raises an error if the mesh is not closed."""
    return manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.asarray(mesh.vertices, dtype=np.float64),
                                                 tri_verts=np.asarray(mesh.faces, dtype=np.uint64)))


def _to_trimesh(manifold):
    mesh = manifold.to_mesh64()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts).astype(np.int64), process=False)


def clip_to_skin(mesh, skin, max_dropped=0.02):
    """
    Keep the part of a HIT tissue mesh that is inside the skin.
    :param mesh: Tissue mesh; broken shells (usually small fragments) are dropped
    :param skin: Closed skin mesh
    :param max_dropped: Largest part of the tissue volume that the dropped shells may have
    """
    try:
        tissue = _to_manifold(mesh)
    except Exception:
        closed = []
        for shell in mesh.split(only_watertight=False):
            try:
                _to_manifold(shell)
                closed.append(shell)
            except Exception:
                continue
        if not closed:
            raise ValueError("The tissue mesh has no closed part")
        kept = trimesh.util.concatenate(closed)
        dropped = abs(mesh.volume - kept.volume) / abs(mesh.volume)
        print(f"Dropped broken shells: {dropped * 100:.2f}% of the tissue volume")
        if dropped > max_dropped:
            raise ValueError(f"{dropped * 100:.1f}% of the tissue volume is not a closed mesh")
        tissue = _to_manifold(kept)

    return _to_trimesh(tissue ^ _to_manifold(skin))


def cut_tissue(body, mesh, joints, planes=None):
    """
    Cut one segment out of a clipped HIT tissue mesh, with the same planes as segment.cut_segment.
    :param body: Name of the segment
    :param mesh: Closed tissue mesh from clip_to_skin
    :param joints: Joint positions, shape (N, 3)
    :param planes: {(body, cut index): (normal, point)}, replaces the planes of cut_per_segment
    """
    whole = _to_manifold(mesh)
    part = whole
    beyond = [] # Tissue on the other side of a safety cut also belongs to the segment
    segment_name, side = segment.split_body_name(body)
    for cut_idx, cut in segment.cut_per_segment[segment_name].items():
        if planes and (body, cut_idx) in planes:
            normal, point = planes[body, cut_idx]
        else:
            normal = segment.parse_normal(cut['normal'], joints, side)
            point = segment.parse_entry(cut['joint'], joints, side)
        normal = np.ravel(normal) / np.linalg.norm(normal)
        offset = float(normal @ np.ravel(point))
        if 'safety_cut' in cut:
            beyond.append(whole.trim_by_plane(tuple(-normal), -offset))
        part = part.trim_by_plane(tuple(normal), offset)
    for other in beyond:
        part = part + other
    return segment.empty_fallback_mesh() if part.is_empty() else _to_trimesh(part)
