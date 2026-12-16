import bpy
import bmesh
import io
import tempfile
import trimesh
import numpy as np
import os

def bisect_and_repair_mesh(tri_mesh: trimesh.Trimesh, plane_normal, plane_origin, blender_object=None) -> trimesh.Trimesh:
    if blender_object is None:
        # Save input trimesh to a temporary file (e.g., STL format)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp_in:
            tri_mesh.export(tmp_in.name)
            tmp_in_path = tmp_in.name

        # Clear existing mesh data in Blender
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)

        # Import the mesh into Blender
        bpy.ops.wm.stl_import(filepath=tmp_in_path)
        obj = bpy.context.selected_objects[0]
        bpy.context.view_layer.objects.active = obj

    else: 
        # Use the provided Blender object
        obj = blender_object
        bpy.context.view_layer.objects.active = obj

    # Enter edit mode and get bmesh
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action='SELECT')
    
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.faces.ensure_lookup_table()
    mesh.verts.ensure_lookup_table()

    # Perform bisect
    geom = mesh.verts[:] + mesh.edges[:] + mesh.faces[:]
    bmesh.ops.bisect_plane(
        mesh,
        geom=geom,
        plane_co=plane_origin,
        plane_no=plane_normal,
        use_snap_center=False,
        clear_inner=False,
        clear_outer=True,
    )

    # Cap the cut
    bmesh.ops.holes_fill(mesh, edges=mesh.edges, sides=0)
    bmesh.update_edit_mesh(obj.data)

    # Exit edit mode
    bpy.ops.object.mode_set(mode='OBJECT')

    # Export the result
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stl") as tmp_out:
        tmp_out_path = tmp_out.name
        if bpy.app.version >= (4, 0, 0):
            bpy.ops.wm.stl_export(
                filepath=tmp_out_path,
                export_selected_objects=True,
            )
        else:
            bpy.ops.export_mesh.stl(
                filepath=tmp_out_path,
                use_selection=True,
            )

    # Load back into Trimesh
    repaired_mesh = trimesh.load(tmp_out_path)
    if type(repaired_mesh) == trimesh.Scene:
        repaired_mesh = repaired_mesh.dump()
        repaired_mesh = trimesh.util.concatenate(repaired_mesh)

    # Cleanup temp files
    if blender_object is None:
        # Only remove the temp files if we created them
        os.remove(tmp_in_path)
    os.remove(tmp_out_path)

    # Return the blender object and the repaired mesh
    return repaired_mesh, obj


# Every full-body mesh is cut into all segments, so the imported meshes are kept: {hash of the trimesh: mesh arrays}
_prepared = {}
_MAX_PREPARED = 8 # HIT uses 5 meshes, SOMA 6


def _get_array(collection, attribute, width, dtype):
    array = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(attribute, array)
    return array.reshape(-1, width)


def _prepare_mesh(tri_mesh):
    """
    Import a trimesh into Blender and make its normals consistent.
    :return: Vertices (N, 3), edges (E, 2), and the vertices (F, 3) and edges (F, 3) of each triangle
    """
    key = hash(tri_mesh)
    if key not in _prepared:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "mesh.stl")
            tri_mesh.export(path)
            bpy.ops.object.select_all(action='DESELECT')
            bpy.ops.wm.stl_import(filepath=path)
        obj = bpy.context.selected_objects[0]
        data = obj.data
        bm = bmesh.new()
        bm.from_mesh(data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(data)
        bm.free()
        arrays = (
            _get_array(data.vertices, "co", 3, np.float32),
            _get_array(data.edges, "vertices", 2, np.int32),
            _get_array(data.loops, "vertex_index", 1, np.int32).reshape(-1, 3),
            _get_array(data.loops, "edge_index", 1, np.int32).reshape(-1, 3),
        )
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(data)
        if len(_prepared) >= _MAX_PREPARED:
            _prepared.pop(next(iter(_prepared))) # Oldest one
        _prepared[key] = arrays
    return _prepared[key]


def _load_bmesh(bm, vertices, edges, faces, face_edges):
    """
    Fill an empty bmesh with a part of a prepared mesh. The order and direction of the edges is kept, because the
    rounding of the cut points depends on it.
    """
    used_edges, face_edges = np.unique(face_edges, return_inverse=True)
    edges = edges[used_edges]
    used_vertices = np.unique(edges)
    new_index = np.zeros(len(vertices), dtype=np.int32)
    new_index[used_vertices] = np.arange(len(used_vertices))

    data = bpy.data.meshes.new("segment")
    data.vertices.add(len(used_vertices))
    data.vertices.foreach_set("co", vertices[used_vertices].ravel())
    data.edges.add(len(edges))
    data.edges.foreach_set("vertices", new_index[edges].ravel())
    data.loops.add(faces.size)
    data.loops.foreach_set("vertex_index", new_index[faces].ravel())
    data.loops.foreach_set("edge_index", face_edges.astype(np.int32).ravel())
    data.polygons.add(len(faces))
    data.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    data.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
    bm.from_mesh(data)
    bpy.data.meshes.remove(data)


def mesh_to_trimesh(data):
    """
    Convert Blender mesh data to a trimesh, with the same result as exporting it to STL and loading that file.
    """
    data.calc_loop_triangles()
    vertices = np.empty(len(data.vertices) * 3, dtype=np.float32)
    data.vertices.foreach_get("co", vertices)
    faces = np.empty(len(data.loop_triangles) * 3, dtype=np.int32)
    data.loop_triangles.foreach_get("vertices", faces)
    triangles = vertices.reshape(-1, 3)[faces.reshape(-1, 3)]

    normals = np.cross(triangles[:, 0] - triangles[:, 1], triangles[:, 1] - triangles[:, 2])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)

    blob = np.zeros(len(triangles), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    blob["normal"] = normals
    blob["vertices"] = triangles
    stl = bytes(80) + np.uint32(len(triangles)).tobytes() + blob.tobytes()

    result = trimesh.load(io.BytesIO(stl), file_type="stl")
    if isinstance(result, trimesh.Scene):
        result = trimesh.util.concatenate(result.dump())
    return result


def bisect_and_repair_mesh_sequence(tri_mesh: trimesh.Trimesh, planes) -> trimesh.Trimesh:
    """
    Cut a mesh with several planes and cap each cut. Same result as calling bisect_and_repair_mesh once per plane, but
    only the final mesh leaves Blender, which is several times faster.
    :param planes: List of (plane_normal, plane_origin)
    """
    vertices, edges, faces, face_edges = _prepare_mesh(tri_mesh)
    # Faces that lie completely on the removed side of the first plane never have to enter Blender
    normal, origin = np.asarray(planes[0][0], dtype=float), np.asarray(planes[0][1], dtype=float)
    distance = (vertices - origin) @ (normal / np.linalg.norm(normal))
    keep = (distance[faces] <= 1e-4).any(axis=1)

    bm = bmesh.new()
    data = bpy.data.meshes.new("result")
    try:
        _load_bmesh(bm, vertices, edges, faces[keep], face_edges[keep])
        for i, (plane_normal, plane_origin) in enumerate(planes):
            if i > 0: # Already done for the first cut
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bmesh.ops.bisect_plane(
                bm,
                geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                plane_co=plane_origin,
                plane_no=plane_normal,
                use_snap_center=False,
                clear_inner=False,
                clear_outer=True,
            )
            # Cap the cut
            bmesh.ops.holes_fill(bm, edges=bm.edges, sides=0)
        bm.to_mesh(data)
        return mesh_to_trimesh(data)
    finally:
        bm.free()
        bpy.data.meshes.remove(data)
