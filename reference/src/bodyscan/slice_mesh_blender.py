import bpy
import numpy as np
import trimesh
from src.bodyscan.bisect_blender import mesh_to_trimesh


def _add_object(name, mesh):
    """
    Add a trimesh to the Blender scene, with the same result as importing its STL file. Blender 3.4 reads STL files in
    plain Python, which takes seconds for the HIT meshes.
    """
    corners = np.asarray(mesh.triangles, dtype=np.float32).reshape(-1, 3) + 0.0 # -0.0 and 0.0 are the same point
    # Merge equal points, in order of their first appearance
    _, first, inverse = np.unique(corners.view("V12").ravel(), return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order))
    faces = rank[inverse.ravel()].reshape(-1, 3)

    data = bpy.data.meshes.new(name)
    data.vertices.add(len(order))
    data.vertices.foreach_set("co", corners[first[order]].ravel())
    data.loops.add(faces.size)
    data.loops.foreach_set("vertex_index", faces.ravel())
    data.polygons.add(len(faces))
    data.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    data.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
    data.update(calc_edges=True)
    data.validate()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def slice_mesh_with_blender(
    target_mesh: trimesh.Trimesh,
    cutter_mesh: trimesh.Trimesh,
    operation="DIFFERENCE",
) -> trimesh.Trimesh:
    assert operation in {"DIFFERENCE", "INTERSECT", "UNION"}, "Invalid operation type"

    target_obj = _add_object("Target", target_mesh)
    cutter_obj = _add_object("Cutter", cutter_mesh)
    meshes = [target_obj.data, cutter_obj.data]
    try:
        bool_mod = target_obj.modifiers.new(
            name="BooleanCut",
            type="BOOLEAN",
        )
        bool_mod.object = cutter_obj
        bool_mod.operation = operation

        bpy.context.view_layer.objects.active = target_obj
        bpy.ops.object.modifier_apply(modifier=bool_mod.name)
        return mesh_to_trimesh(target_obj.data)
    finally:
        bpy.data.objects.remove(target_obj)
        bpy.data.objects.remove(cutter_obj)
        for data in meshes:
            bpy.data.meshes.remove(data)
