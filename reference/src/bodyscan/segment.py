import json
import os
import numpy as np
import sys
from SKEL.skel import kin_skel
import trimesh
import pymeshfix
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from src.bodyscan.bisect_blender import bisect_and_repair_mesh, bisect_and_repair_mesh_sequence


all_bodies = ['toes_r', 'calcn_r', 'tibia_r', 'femur_r', 'pelvis', 'lumbar_body', 'humerus_r','ulna_r', 'hand_r',
              'toes_l', 'calcn_l', 'tibia_l', 'femur_l', 'humerus_l', 'ulna_l', 'hand_l']
mri_bodies = ['toes_r', 'calcn_r', 'tibia_r', 'femur_r', 'pelvis', 'lumbar_body',
              'toes_l', 'calcn_l', 'tibia_l', 'femur_l', 'humerus_l', 'humerus_r']

global _mesh_name
_mesh_name = None
# We start at the edges of the kinematic tree and work our way inwards
# _m represents the other (mirrored) joint
cut_per_segment = {
    'toes': {
        0: {
            "joint": "toes",
            "normal": {
                "type": "two_point",
                "points": ["calcn", "toes"] # order matters, always pointing towards the inside
            }
        },
        1: {
            "joint": ["toes_m", "toes"], # List means that we take the middle point
            "normal": {
                "type": "two_point",
                "points": ["toes_m", "toes"]
            },
        },
        2: { # Remove everything above the knee - the head would come into frame otherwise
            "joint": "tibia", # List means that we take the middle point
            "normal": {
                "type": "two_point",
                "points": ["tibia", "toes"]
            }
        }
    },
    'calcn': { # We skip the talus later and make it massless (subtalar is locked anyways)
        0: { # Remove toes
            "joint": "toes",
            "normal": {
                "type": "two_point",
                "points": ["toes", "calcn"]
            }
        },
        1: { # Remove talus and upwards
            "joint": "talus",
            "normal": {
                "type": "two_point",
                "points": ["tibia", ["talus","toes"]] # btw. tibia is the origin of the tibia - so the knee
            }
        },
        2: { # Remove other foot
            "joint": ["talus_m", "talus"],# Be a bit closer to the origin talus --> HIT is not perfect
            "normal": {
                "type": "two_point",
                "points": ["talus_m", "talus"] 
            },
        }
    },
    'tibia': {
        0: { # Remove calcn
            "joint": "talus",
            "normal": {
                "type": "two_point",
                "points": [["talus","toes"], "tibia"]
            }
        },
        1: { # Remove femur
            "joint": "tibia",
            "normal": {
                "type": "two_normal_avg",
                "points_outer": ["femur", "tibia"], # outside
                "points_inner": ["talus", "tibia"]
            }
        },
        2: { # Remove other leg
            "joint": ["tibia_m", "tibia"], # Be a bit closer to the origin tibia --> HIT is not perfect
            "normal": {
                "type": "two_point",
                "points": ["tibia_m", "tibia"]
            }
        }
    },
    'femur': {
        0: { # Remove femur
            "joint": "tibia",
            "normal": {
                "type": "two_normal_avg",
                "points_outer": ["talus", "tibia"],
                "points_inner": ["femur", "tibia"]
            }
        },
        1: { # Remove pelvis
            "joint": "femur",
            "normal": {
                "type": "two_point",
                "points": [["femur_m", "femur", "lumbar_body"], "femur"] # a list of points means that we take the average point
            }
        },
        2: { # Remove other leg
            "joint": ["femur", "femur_m"],
            "normal": {
                "type": "two_point",
                "points": ["femur_m", "femur"]
            }
        },
        3: { # Remove lumbar and higher
            "joint": "lumbar_body",
            "normal": {
                "type": "two_point",
                "points": ["lumbar_body", ["femur_m", "femur"]],
            }
        },
        4: { # Remove arm
            "joint": ['hand','femur'],
            "normal": {
                "type": "two_point",
                "points": ["hand", "femur"]
            }
        }
    },
    'pelvis': {
        0: { # Remove femur
            "joint": "femur",
            "normal": {
                "type": "two_point",
                "points": ["femur", ["femur_m", "femur", "lumbar_body"]] # a list of points means that we take the average point
            }
        },
        1: { # Remove other femur
            "joint": "femur_m",
            "normal": {
                "type": "two_point",
                "points": ["femur_m", ["femur_m", "femur", "lumbar_body"]] # a list of points means that we take the average point
            }
        },
        2: { # Remove lumbar and higher
            "joint": ["lumbar_body", "femur_m", "femur", "lumbar_body", "lumbar_body"], # Lumbar in opensim is much lower
            "normal": {
                "type": "two_normal_avg",
                "points_outer": ["thorax", "lumbar_body"],
                "points_inner": [["femur_m", "femur"], "lumbar_body"],
            },
        },
    },
    'lumbar_body': {
        0: { # Remove lumbar and higher
            "joint": ["lumbar_body", "femur_m", "femur", "lumbar_body", "lumbar_body"], # Lumbar in opensim is much lower
            "normal": {
                "type": "two_normal_avg",
                "points_outer": [["femur_m", "femur"], "lumbar_body"],
                "points_inner": ["thorax", "lumbar_body"],
            },
        },
        1: { # Remove arm
            "joint": "humerus",
            "normal": {
                "type": "two_point",
                "points": ["humerus", ["lumbar_body","thorax","thorax","thorax"]] # take some
            },
        },
        2: { # Remove other arm
            "joint": "humerus_m",
            "normal": {
                "type": "two_point",
                "points": ["humerus_m", ["lumbar_body","thorax","thorax","thorax"]] # take some
            },
        },
        3:  {
            "joint": ["head","thorax"],
            "normal": {
                "type": "two_point",
                "points": ["head", "lumbar_body"]
            },
            "safety_cut": True # The safety cut is there to make sure that the head is not cut off, so we cut it off and back on
        },
        4: { # Remove femur to be safe
            "joint": "femur",
            "normal": {
                "type": "two_point",
                "points": ["femur", ["femur_m", "femur", "lumbar_body"]] # a list of points means that we take the average point
            }
        },
        5: { # Remove other femur
            "joint": "femur_m",
            "normal": {
                "type": "two_point",
                "points": ["femur_m", ["femur_m", "femur", "lumbar_body"]] # a list of points means that we take the average point
            }
        },
    },
    "humerus": {
        0: { # Remove other arm
            "joint": "humerus",
            "normal": {
                "type": "two_point",
                "points": [["lumbar_body","thorax","thorax","thorax"], "humerus"] # take some
            },
        },
        1:  {
            "joint": "head",
            "normal": {
                "type": "two_point",
                "points": ["head", "lumbar_body"]
            },
        },
        2:  {
            "joint": "ulna",
            "normal": {
                "type": "two_normal_avg",
                "points_outer": ["hand", "ulna"],
                "points_inner": ["humerus", "ulna"],
            },
        },
    },
    "ulna": {
        0: { # Remove hand
            "joint": "hand",
            "normal": {
                "type": "two_point",
                "points": ["hand", "ulna"]
            },
        },
        1: {
            "joint": "ulna",
            "normal": {
                "type": "two_normal_avg",
                "points_outer": ["humerus", "ulna"],
                "points_inner": ["hand", "ulna"],
            },
        },
        2: {
            "joint": ["ulna", "femur"],
            "normal": {
                "type": "two_point",
                "points": ["femur", "ulna"]
            },
        }
    },
    "hand": {
        0: { # Remove ulna
            "joint": "hand",
            "normal": {
                "type": "two_point",
                "points": ["ulna", "hand"]
            },
        },
        1: { # Remove everything that can be lower body
            "joint": ["hand","femur"],
            "normal": {
                "type": "two_point",
                "points": ["femur", "hand"]
            },
        }
    },
} # Time to test this before going further


def remove_stray_pieces(result_meshes, joints, outer_mesh):
    """
    The cut planes are infinite, so a segment can also contain a slice of the waist (ulna), of the foot (hand)
    or of the knee (toes). Keep only the outer piece around the limb, and the inner tissue that belongs to it.
    :param result_meshes: Dictionary of cut meshes, [mesh_name][body]; changed in place
    :param joints: Joint positions, shape (N, 3)
    :param outer_mesh: Name of the outermost mesh (skin)
    """
    distal_joint = {'humerus': 'ulna', 'ulna': 'hand', 'hand': 'hand', 'calcn': 'toes', 'toes': 'toes'}
    for body in all_bodies:
        segment_name, _, side = body.partition('_')
        if segment_name not in distal_joint:
            continue
        outer_pieces = list(result_meshes[outer_mesh][body].split(only_watertight=False))
        if len(outer_pieces) < 2:
            continue
        # The limb is the piece closest to the middle of the bone
        center = parse_entry([segment_name, distal_joint[segment_name]], joints, side)
        trees = [cKDTree(piece.vertices) for piece in outer_pieces]
        limb = np.argmin([tree.query(center)[0] for tree in trees])
        print(f"{body}: removing {len(outer_pieces) - 1} piece(s) that are not part of the limb")
        for mesh_name in result_meshes:
            if mesh_name == outer_mesh:
                result_meshes[mesh_name][body] = outer_pieces[limb]
                continue
            kept = [piece for piece in result_meshes[mesh_name][body].split(only_watertight=False)
                    if np.argmin([tree.query(piece.vertices)[0].mean() for tree in trees]) == limb]
            result_meshes[mesh_name][body] = trimesh.util.concatenate(kept) if kept else empty_fallback_mesh()


def empty_fallback_mesh():
    return trimesh.Trimesh(
        vertices=np.zeros((4, 3)),
        faces=np.array([
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 1],
            [1, 2, 3],
        ]),
        process=False,
    )


def ensure_trimesh(mesh_obj):
    """
    Convert trimesh.Scene to trimesh.Trimesh if possible.
    If Blender/trimesh returns an empty Scene, raise a clear error.
    """
    if isinstance(mesh_obj, trimesh.Trimesh):
        return mesh_obj

    if isinstance(mesh_obj, trimesh.Scene):
        try:
            dumped = mesh_obj.dump(concatenate=True)
            if isinstance(dumped, trimesh.Trimesh) and len(dumped.faces) > 0:
                return dumped
        except Exception:
            pass

        geometries = [
            geom for geom in mesh_obj.geometry.values()
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0
        ]

        if geometries:
            return trimesh.util.concatenate(geometries)

        raise ValueError("Received an empty trimesh.Scene with no usable Trimesh geometry.")

    return mesh_obj

def ensure_trimesh(mesh_obj):
    """
    Convert trimesh.Scene to trimesh.Trimesh if needed.
    Blender/trimesh sometimes loads exported STL files as Scene objects.
    """
    if isinstance(mesh_obj, trimesh.Scene):
        geometries = [
            geom for geom in mesh_obj.geometry.values()
            if isinstance(geom, trimesh.Trimesh)
        ]

        if not geometries:
            raise ValueError("Received a trimesh.Scene with no Trimesh geometry.")

        if len(geometries) == 1:
            return geometries[0]

        return trimesh.util.concatenate(geometries)

    return mesh_obj
def parse_entry(item_, joints, side):
    c_side = "r" if side == "l" else "l"
    if isinstance(item_, str):
        if item_[-2:] == "_m":
            return joints[kin_skel.skel_joints_name.index(f"{item_[:-2]}_{c_side}")]
        elif item_ in ['lumbar_body', 'thorax', 'head', 'torso']:
            return joints[kin_skel.skel_joints_name.index(item_)]
        else:
            return joints[kin_skel.skel_joints_name.index(f"{item_}_{side}")]
    elif isinstance(item_, list):
        # Average the points
        points = [parse_entry(p, joints, side) for p in item_]
        return np.mean(points, axis=0)
    else:
        raise ValueError("Unknown item type")


def parse_normal(normal, joints, side):
    if normal['type'] == "two_point":
        p1 = parse_entry(normal['points'][0], joints, side)
        p2 = parse_entry(normal['points'][1], joints, side)
        return p2 - p1
    elif normal['type'] == "two_normal_avg":
        # Get both normals as a normalized vector
        p1 = parse_entry(normal['points_outer'][0], joints, side)
        p2 = parse_entry(normal['points_outer'][1], joints, side)
        n1 = p2 - p1
        n1 = n1 / np.linalg.norm(n1)
        p1 = parse_entry(normal['points_inner'][0], joints, side)
        p2 = parse_entry(normal['points_inner'][1], joints, side)
        n2 = p2 - p1
        n2 = n2 / np.linalg.norm(n2)
        return (n1 - n2) / 2
    else:
        raise ValueError("Unknown normal type")


def get_plane(body, cut_idx, joints):
    """ Normal (towards the segment) and a point of a cut plane """
    segment_name, side = split_body_name(body)
    cut = cut_per_segment[segment_name][cut_idx]
    return parse_normal(cut['normal'], joints, side), parse_entry(cut['joint'], joints, side)


def split_body_name(body):
    """ 'ulna_l' -> ('ulna', 'l'); bodies without a side use the right side """
    if body[-2:] in ["_m", "_l", "_r"]:
        segment_name, side = body.split("_")
        return segment_name, side
    return body, "r"


# === Cut planes next to the arms ===
# The planes in cut_per_segment only depend on the joints. With the arms close to the body, they cut through the
# arm itself or include a part of the trunk. adjust_arm_planes moves each of these planes as little as needed, so
# that the labelled SMPL skin of the two body parts ends up on the correct sides. If it already does, the plane is
# not changed.
SMPL_LABELS = os.path.join("SMPL-Fitting", "smpl_vert_segmentation.json")
N_SMPL_VERTICES = 6890
LENGTH_SCALE = 0.2 # m, an offset of this size counts as much as a tilt of about 1 rad
VIOLATION_WEIGHT = 1e4 # High: staying at the original plane only matters if the skin is already separated
SHOULDER_SHARE = 1 / 3 # Upper part of the upper arm that the shoulder plane may cut through
SHOULDER_RADIUS = 0.12 # m, trunk skin this close to the shoulder joint may be cut as well
TRUNK = ['hips', 'spine', 'spine1', 'spine2']


def load_labels():
    with open(SMPL_LABELS) as f:
        return {name: np.array(idx) for name, idx in json.load(f).items()}


def skel_offset(smpl_vertices, skel_vertices):
    """
    Remaining offset between the SMPL and SKEL skins, which share their vertices. Arms and head are not part of the fit
    """
    idx = np.unique(np.concatenate([v for name, v in load_labels().items()
                                    if not any(part in name for part in ('Arm', 'Hand', 'head', 'neck'))]))
    return (smpl_vertices[idx] - skel_vertices[idx]).mean(axis=0)


def separate(normal, point, keep, remove):
    """
    Plane closest to the given one that has the points to keep on its positive side and the others on the negative
    :return: normal and a point on the plane
    """
    n0 = normal / np.linalg.norm(normal)
    keep, remove = (keep - point) / LENGTH_SCALE, (remove - point) / LENGTH_SCALE
    if (keep @ n0 >= 0).all() and (remove @ n0 <= 0).all():
        return normal, point
    keep, remove = keep[ConvexHull(keep).vertices], remove[ConvexHull(remove).vertices] # Inner points do not matter

    def loss(x):
        v_keep, v_remove = np.minimum(keep @ x[:3] + x[3], 0), np.maximum(remove @ x[:3] + x[3], 0)
        value = np.sum((x[:3] - n0) ** 2) + x[3] ** 2
        value += VIOLATION_WEIGHT * (np.mean(v_keep ** 2) + np.mean(v_remove ** 2))
        g_keep, g_remove = 2 * VIOLATION_WEIGHT * v_keep / len(keep), 2 * VIOLATION_WEIGHT * v_remove / len(remove)
        grad = np.append(2 * (x[:3] - n0) + g_keep @ keep + g_remove @ remove, 2 * x[3] + g_keep.sum() + g_remove.sum())
        return value, grad

    x = minimize(loss, np.append(n0, 0.0), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
    length = np.linalg.norm(x[:3])
    n, d = x[:3] / length, x[3] / length * LENGTH_SCALE
    return n, point - d * n


def adjust_arm_planes(vertices, joints):
    """
    :param vertices: Skin vertices in SMPL order, shape (6890, 3)
    :param joints: Joint positions, shape (N, 3)
    :return: {(body, cut index): (normal, point)} for every plane next to an arm
    """
    labels = load_labels()
    part = lambda *names: vertices[np.unique(np.concatenate([labels[name] for name in names]))]
    original = lambda body, cut_idx: get_plane(body, cut_idx, joints)
    trunk = part(*TRUNK)
    planes = {}
    for side, name, other, mirrored_cut in (("r", "right", "left", 1), ("l", "left", "right", 2)):
        arm, forearm = part(f"{name}Arm"), part(f"{name}ForeArm")
        hand = part(f"{name}Hand", f"{name}HandIndex1")
        thigh = part(f"{name}UpLeg")
        # The part of the upper arm away from the shoulder
        shoulder, elbow = parse_entry("humerus", joints, side), parse_entry("ulna", joints, side)
        along = (arm - shoulder) @ (elbow - shoulder) / np.sum((elbow - shoulder) ** 2)
        arm = arm[along > SHOULDER_SHARE]
        # Shoulder: upper arm and torso share this plane, so that no tissue is lost or counted twice
        far_trunk = trunk[np.linalg.norm(trunk - shoulder, axis=1) > SHOULDER_RADIUS]
        normal, point = separate(*original(f"humerus_{side}", 0), np.vstack([arm, forearm, hand]), far_trunk)
        planes[f"humerus_{side}", 0] = (normal, point)
        planes["lumbar_body", mirrored_cut] = (-normal, point)
        # Forearm and hand against everything else
        legs = part(*[f"{s}{p}" for s in (name, other) for p in ("UpLeg", "Leg", "Foot", "ToeBase")])
        other_arm = part("head", *[f"{other}{p}" for p in ("Arm", "ForeArm", "Hand", "HandIndex1")])
        rest = np.vstack([trunk, legs, other_arm])
        planes[f"ulna_{side}", 2] = separate(*original(f"ulna_{side}", 2), forearm, rest)
        planes[f"hand_{side}", 1] = separate(*original(f"hand_{side}", 1), hand, rest)
        planes[f"femur_{side}", 4] = separate(*original(f"femur_{side}", 4), thigh, np.vstack([forearm, hand]))
    return planes


def parse_mask(mask, joints, side, mesh):
    normal = parse_normal(mask['normal'], joints, side)
    joint = parse_entry(mask['joint'], joints, side)
    # Find all vertices on the mesh that are on the side of the normal
    vertices = mesh.vertices
    mask = np.dot(vertices - joint, normal) < 0
    # Get all faces indices that have vertices on "our" side
    face_idx = np.nonzero(mask[mesh.faces].all(axis=1))[0]
    return face_idx


def cut_segment(segment_name, meshes, joints, allow_convex_hull="default", try_fix=True, split_first=False, mesh_name=None, planes=None):
    """
        Inputs:
            segment_name: str, the name of the segment
            meshes: list of trimesh.Trimesh, the meshes to cut
            joints: torch.Tensor, the joints, shape (N, 3)
            planes: dict, {(body, cut index): (normal, point)}, replaces the planes of cut_per_segment
        Outputs:
            trimesh.Trimesh
    """

    # Normalize input: sometimes caller passes one mesh, sometimes list of meshes
    if isinstance(meshes, (trimesh.Trimesh, trimesh.Scene)):
        meshes = [ensure_trimesh(meshes)]
    else:
        fixed_meshes = []
        for m in meshes:
            try:
                fixed_meshes.append(ensure_trimesh(m))
            except Exception as e:
                print(f"Warning: unusable input mesh for {segment_name}: {e}")
        meshes = fixed_meshes

    body = segment_name
    segment_name, side = split_body_name(body)

    if segment_name not in cut_per_segment:
        if segment_name != "torso":
            print(f"Warning: {segment_name} not found in cut_per_segment. Returning fallback mesh.")
            return empty_fallback_mesh()
        
    if allow_convex_hull == "default":
        allow_convex_hull = True if segment_name in ['toes','calcn'] else False
    if allow_convex_hull == "no":
        allow_convex_hull = False


    # Get the planes
    cuts = {}
    cuts_dict = cut_per_segment[segment_name]
    for cut_idx, cut in cuts_dict.items():
        cuts[cut_idx] = {}
        cuts[cut_idx]['normal'] = parse_normal(cut['normal'], joints, side) #+ 1e-3 * np.random.randn(3)
        cuts[cut_idx]['joint'] = parse_entry(cut['joint'], joints, side) #+ 1e-3 * np.random.randn(3)
        if planes and (body, cut_idx) in planes:
            cuts[cut_idx]['normal'], cuts[cut_idx]['joint'] = planes[body, cut_idx]
        # Check if mask is present
        if 'safety_cut' in cut:
            cuts[cut_idx]['safety_cut'] = cut['safety_cut']

    # Cut the meshes
    cut_meshes = []
    for mesh in meshes:
        try:
            mesh = ensure_trimesh(mesh)
        except Exception as e:
            print(f"Warning: input mesh for {segment_name} is not usable: {e}. Replacing with fallback mesh.")
            mesh = empty_fallback_mesh()

        safety_copy = mesh.copy()
        if not split_first:
            for cut_idx, cut in cuts.items():
                if 'safety_cut' in cut:
                    try:
                        safety_result = ensure_trimesh(safety_copy).slice_plane(
                            plane_origin=cut['joint'],
                            plane_normal=-cut['normal'],
                            cap=True
                        )
                        safety_result = ensure_trimesh(safety_result)
                        cut_meshes.append(safety_result)
                    except Exception as e:
                        print(f"Warning: safety cut failed for {segment_name} cut {cut_idx}: {e}. Skipping safety cut.")
            mesh = bisect_and_repair_mesh_sequence(mesh, [(-cut['normal'], cut['joint']) for cut in cuts.values()])
            if mesh.is_watertight:
                cut_meshes.append(mesh)
            else:
                if not try_fix:
                    print(f"Warning: resulting mesh {segment_name} is not watertight")
                submeshes = mesh.split(only_watertight=False)
                for submesh in submeshes:
                    if submesh.is_watertight:
                        cut_meshes.append(submesh)
                    else:
                        if len(submesh.faces) < 3:
                            continue # SKEL contains a lot of broken faces
                        submesh.fill_holes()
                        submesh.fix_normals()
                        trimesh.repair.fix_winding(submesh)
                        trimesh.repair.fix_inversion(submesh)
                        if submesh.is_watertight:
                            print('Repaired with trimesh')
                            cut_meshes.append(submesh)
                        if try_fix:  # Don't try to fix SKEL
                            meshfix = pymeshfix.MeshFix(
                                submesh.vertices,
                                submesh.faces,
                            )
                            meshfix.repair()
                            fixed_vertices = np.asarray(meshfix.points)
                            fixed_faces_raw = np.asarray(meshfix.faces)

                            if fixed_faces_raw.ndim == 1:
                                if (
                                    fixed_faces_raw.size % 4 == 0
                                    and np.all(fixed_faces_raw[::4] == 3)
                                ):
                                    fixed_faces = fixed_faces_raw.reshape(-1, 4)[:, 1:4]
                                elif fixed_faces_raw.size % 3 == 0:
                                    fixed_faces = fixed_faces_raw.reshape(-1, 3)
                                else:
                                    raise ValueError(
                                        f"Unexpected MeshFix face array: "
                                        f"{fixed_faces_raw.shape}"
                                    )
                            else:
                                fixed_faces = fixed_faces_raw.reshape(-1, 3)
                            submesh = trimesh.Trimesh(
                                vertices=fixed_vertices,
                                faces=fixed_faces,
                                process=False,
                            )
                            if submesh.is_watertight:
                                print('Repaired with pymeshfix')
                                cut_meshes.append(submesh)
                        if len(submesh.faces) < 3:
                            continue
                        if not submesh.is_watertight:
                            if allow_convex_hull:
                                print('Could not repair mesh, fallback to convex hull')
                                cut_meshes.append(trimesh.convex.convex_hull(submesh))
        else:
            cut_meshes = []
            global _mesh_name
            global _submeshes

            if _mesh_name == mesh_name:
                # In this case (MRI) we cut the mesh first and then split it
                submeshes = _submeshes
            else:
                # In this case (MRI) we split the mesh first and then cut it
                # Try to fix with meshfix first
                #submesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)

                submeshes = mesh.split(only_watertight=False)
                _submeshes = submeshes
                #_submeshes = [mesh]
                _mesh_name = mesh_name
            for submesh_ in submeshes:
                for cut_idx, cut in cuts.items():
                    # Cut the mesh
                    if 'safety_cut' in cut:
                        cut_meshes.append(
                            submesh_.slice_plane(plane_origin=cut['joint'], plane_normal=-cut['normal'], cap=True))
                    try:
                        submesh_ = bisect_and_repair_mesh(submesh_, plane_origin=cut['joint'], plane_normal=-cut['normal'])
                        if type(submesh_) is trimesh.Scene:
                            submesh_ = submesh_.dump(concatenate=True)
                    except Exception as e:
                        submesh_ = trimesh.Trimesh(vertices=np.zeros((4, 3)), faces=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]]))
                        print(f"Error slicing mesh {segment_name} with cut {cut_idx}: {e}, replacing with empty mesh")
                if submesh_.is_watertight:
                    cut_meshes.append(submesh_)
                else:
                    if not try_fix:
                        print(f"Warning: resulting mesh {segment_name} is not watertight") # Actually split again because slice_plane might create additional bodies
                        continue
                    try:
                        sms = submesh_.split(only_watertight=False)
                    except Exception as e:
                        print(f"Error splitting mesh {segment_name} with cut {cut_idx}: {e}, replacing with empty mesh")
                        print(f"Lost [{len(submesh_.faces)}] faces")
                        continue
                    for submesh in sms:
                        if len(submesh.faces) <= 4:
                            continue
                        submesh.fill_holes()
                        submesh.fix_normals()
                        trimesh.repair.fix_winding(submesh)
                        trimesh.repair.fix_inversion(submesh)
                        if submesh.is_watertight:
                            print('Repaired with trimesh')
                            cut_meshes.append(submesh)
                        if try_fix:
                            meshfix = pymeshfix.MeshFix(
                                submesh.vertices,
                                submesh.faces,
                            )
                            meshfix.repair()

                            fixed_vertices = np.asarray(meshfix.points)
                            fixed_faces_raw = np.asarray(meshfix.faces)

                            if fixed_faces_raw.ndim == 1:
                                if (
                                    fixed_faces_raw.size % 4 == 0
                                    and np.all(fixed_faces_raw[::4] == 3)
                                ):
                                    fixed_faces = fixed_faces_raw.reshape(-1, 4)[:, 1:4]
                                elif fixed_faces_raw.size % 3 == 0:
                                    fixed_faces = fixed_faces_raw.reshape(-1, 3)
                                else:
                                    raise ValueError(
                                        f"Unexpected MeshFix face array: "
                                        f"{fixed_faces_raw.shape}"
                                    )
                            else:
                                fixed_faces = fixed_faces_raw.reshape(-1, 3)

                            submesh = trimesh.Trimesh(
                                vertices=fixed_vertices,
                                faces=fixed_faces,
                                process=False,
                            )

                            if submesh.is_watertight:
                                print('Repaired with pymeshfix')
                                cut_meshes.append(submesh)
                        if len(submesh.faces) < 3:
                            continue
                        if not submesh.is_watertight:
                            if allow_convex_hull:
                                print('Could not repair mesh, fallback to convex hull, no. faces:', submesh.faces.shape[0])
                                cut_meshes.append(trimesh.convex.convex_hull(submesh))
                            else:
                                print(submesh.faces.shape[0], end='-')
    # Check if we have a mesh
    if len(cut_meshes) == 0:
        print(f"Warning: no cut meshes produced for {segment_name}. Returning fallback mesh.")
        return empty_fallback_mesh()
    complete_mesh = trimesh.util.concatenate(cut_meshes)
    complete_mesh.fix_normals() # Somewhere it flips the normals in edge cases
    return complete_mesh


    
