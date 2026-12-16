import pandas as pd
from zstandard.backend_cffi import new_nonzero

from src.bodyscan import segment
from SKEL.skel import kin_skel
import trimesh
import numpy as np

# Densities from https://itis.swiss/virtual-population/tissue-properties/database/density/
default_densities = {
    "HIT":
        {
            "all_torso": 394, # Lung tissue only
            "all": 1050, # All other tissues
            "BT": 1178, # Bone tissue only - the bones aren't very exact
            "AT": 911, # Adipose tissue only
            "LT": 1090, # Lean tissue only
            "LT_torso": 1050,
            "skel": 1178, # Bone tissue only
        },
    "SMPL":
        {
            "all": 1050,
            "skel": 1178,
        },
    "InsideHumans":
        {
            "skin": 911,
            "musc": 1090,
            "skel": 1178,
        },
    "SOMA":
        {
            "skin": 911,
            "musc": 1090,
            "skel": 1178,
        },
    "SKEL":
        {
            "pelvis": 1178,
        },
    "MRI":
        {
            "all": 1050, # All others should be 
            "trabecular_bone": 1178,
            "cortical_bone": 1178,
            "fat": 911,
            "muscle": 1090,
            "lung": 394,
            "other": 1050,
        }
}



SOMA_BODIES = [
    "toes_r",
    "calcn_r",
    "tibia_r",
    "femur_r",
    "pelvis",
    "lumbar_body",
    "toes_l",
    "calcn_l",
    "tibia_l",
    "femur_l",
]


def estimate_bsip(result_meshes, body_orientations, joints, args):
    """
    Estimate the BSIP of the body segments based on the mesh and the orientations
    :param result_meshes: Dictionary of mesh segments
    :param body_orientations: Dictionary of body orientations
    :param args: Arguments
    :return: Dictionary of BSIPs
    """
    if args.pipeline == "MRI":
        all_bodies = segment.mri_bodies
    elif args.pipeline == "SOMA":
        all_bodies = SOMA_BODIES
    else:
        all_bodies = segment.all_bodies
    result = pd.DataFrame(columns=['segment', 'mass', "mass_center", 'inertia'])
    for body in all_bodies:
        mesh_sip = {}
        for mesh_name, mesh in result_meshes.items():
            if body not in mesh:
                raise ValueError(f"Body {body} is not in the mesh {mesh}")
            if args.pipeline == "HIT" and mesh_name == "BT" and args.use_skel:
                continue # Skip this mesh, because we add it to the lean tissue
            elif args.pipeline == "HIT" and mesh_name == "LT" and args.use_skel:
                combined = trimesh.util.concatenate(mesh[body], result_meshes["BT"][body])
                mesh[body] = combined if type(combined) != list else False
            orientation = body_orientations[body]
            joint_position = joints.squeeze()[kin_skel.skel_joints_name.index(body)]
            mass, com, inertia = estimate_segment_bsip(mesh[body], joint_position)
            mesh_sip[mesh_name] = {
                'mesh': mesh[body],
                'mass': mass,
                "mass_center": com,
                'inertia': inertia,
            }

        # Remove overlapping meshes
        if args.pipeline == "HIT" and not args.use_skel:
            mesh_sip = subtract_meshes(mesh_sip, "all", ["AT", "BT", "LT"])
        elif args.pipeline == "HIT" and args.use_skel:
            if mesh_sip["LT"]["mesh"]:
                mesh_sip = subtract_meshes(mesh_sip, "LT", ["skel"]) # Remove SKEL from the lean/bony tissue
            mesh_sip = subtract_meshes(mesh_sip, "all", ["AT", "LT", "skel"]) # Remove the lean tissue from the all
        elif args.pipeline == "SMPL" and args.use_skel:
            mesh_sip = subtract_meshes(mesh_sip, "all", ["skel"])
        elif args.pipeline == "InsideHumans" and args.use_skel:
            mesh_sip = subtract_meshes(mesh_sip, "musc", ["skel"])
            mesh_sip = subtract_meshes(mesh_sip, "skin", ["musc", "skel"])
        elif args.pipeline == "InsideHumans" and not args.use_skel:
            mesh_sip = subtract_meshes(mesh_sip, "skin", ["musc"])
        elif args.pipeline == "SOMA":
            # Reproduce the validated Week-11 SOMA calculation:
            #
            # remaining outer tissue = skin - muscle - skeleton
            #
            # Muscle and skeleton retain their complete cut volumes.
            mesh_sip = subtract_meshes(
                mesh_sip,
                "skin",
                ["musc", "skel"],
            )
        elif args.pipeline == "MRI":
            mesh_sip = subtract_meshes(mesh_sip, "all", ["trabecular_bone", "cortical_bone", "fat", "muscle", "lung"])
        else: # Only the SMPL model, do nothing
            mesh_sip = subtract_meshes(mesh_sip, "all", [])

        # === Factor in the density ===
        for mesh_name, mesh in mesh_sip.items():
            if args.pipeline == "HIT" and mesh_name == "torso":
                mesh['mass'] *= default_densities[args.pipeline][f"{mesh_name}_{body}"]
                mesh['inertia'] *= default_densities[args.pipeline][f"{mesh_name}_{body}"]
            else:
                mesh['mass'] *= default_densities[args.pipeline][mesh_name]
                mesh['inertia'] *= default_densities[args.pipeline][mesh_name]

        # === Sum up the results ===
        mass, com, inertia = combine_sips([(mesh['mass'], mesh['mass_center'], mesh['inertia']) for mesh in mesh_sip.values()])

        # Rotate from the world frame into the segment frame
        com = orientation.T @ com
        inertia = orientation.T @ inertia @ orientation

        result.loc[len(result)] = [body, mass, com, inertia]
    return result


# SMPL results
#Estimated BSIP for calcn_r: mass=0.58, com=[0.01107923 0.00351048 0.08848897], inertia=[[ 1.54056035e-03  1.89716987e-04  6.24708723e-05]
# [-2.85399573e-04  1.59827246e-03  2.63101048e-04]
# [ 1.97623917e-04  1.19995109e-04  3.76568355e-04]]
#Estimated BSIP for tibia_r: mass=2.94, com=[-0.01132348 -0.15808383 -0.05412182], inertia=[[ 0.03419011  0.00036642 -0.00286787]
# [-0.00584912  0.00436177 -0.00213702]
# [ 0.00248532 -0.00265359  0.03441071]]
#Estimated BSIP for femur_r: mass=9.91, com=[-0.02159039 -0.15136532 -0.02333337], inertia=[[ 0.15755671  0.01902932 -0.00930377]
# [-0.01231569  0.04020639  0.00996473]
# [ 0.01084949 -0.00563327  0.15412098]]
#Estimated BSIP for pelvis: mass=15.57, com=[-0.00239888  0.01906724 -0.07285991], inertia=[[ 0.15745727  0.00170896 -0.0056328 ]
# [-0.00413927  0.1587745  -0.01858318]
# [ 0.0027135  -0.01794385  0.16723627]]



def estimate_segment_bsip(mesh, joint_position):
    """
    Volume, center of mass and inertia of a single segment mesh (density 1)
    :param mesh: Mesh of the segment
    :param joint_position: Position of the joint
    :return: Volume, CoM relative to the joint, inertia about that CoM. Both are in the world frame;
        estimate_bsip rotates the final result into the segment frame.
    """
    if not mesh or len(mesh.faces) == 0 or abs(mesh.volume) < 1e-12: # Empty or fallback mesh
        return 0.0, np.zeros(3), np.zeros((3, 3))
    return mesh.volume, mesh.center_mass - joint_position, np.array(mesh.moment_inertia)


def shift_inertia(inertia, mass, com, point):
    """ Parallel axis theorem: inertia about the CoM -> inertia about point, all in the same frame """
    d = com - point
    return inertia + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))


def combine_sips(sips):
    """
    Combine masses, CoMs and inertias (each about its own CoM); a negative mass removes a part
    :param sips: List of (mass, mass_center, inertia)
    :return: Mass, CoM and inertia about the combined CoM
    """
    mass = sum(m for m, _, _ in sips)
    if abs(mass) < 1e-12:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = sum(m * c for m, c, _ in sips) / mass
    inertia = sum(shift_inertia(i, m, c, com) for m, c, i in sips)
    return mass, com, inertia


def subtract_meshes(mesh_sip, target_mesh, subtraction_meshes):
    """
    Remove the meshes that lie inside the target mesh from it, so that no tissue is counted twice
    :param mesh_sip: Dictionary of meshes with mass, mass_center and inertia
    :return: The dictionary, with the target mesh updated
    """
    target = mesh_sip[target_mesh]
    parts = [(target['mass'], target['mass_center'], target['inertia'])]
    for mesh_name in subtraction_meshes:
        part = mesh_sip[mesh_name]
        parts.append((-part['mass'], part['mass_center'], -part['inertia']))
    target['mass'], target['mass_center'], target['inertia'] = combine_sips(parts)
    return mesh_sip
