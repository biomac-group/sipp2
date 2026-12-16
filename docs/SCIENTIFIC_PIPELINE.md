# Scientific Pipeline

This document describes the processing implemented by the current SIPP Web Application.

## 1. Supported workflows

The web page offers only the two Picture modes: *Picture + scaled generic model (SIPP)* (the default) and *Picture + OpenSim (SIPP)*. The SMPL modes below are still implemented in the backend and worker, but the page no longer offers them.

### Picture + OpenSim (SIPP)

```text
front full-body image
→ SAM3D
→ MHR representation
→ MHR → SMPL
→ measured-height calibration
→ selected tissue/geometry branch
→ BSIP estimation
→ uploaded OpenSim model personalization
```

### SMPL + OpenSim (SIPP)

```text
SMPL
→ selected tissue/geometry branch
→ BSIP estimation
→ uploaded OpenSim model personalization
```

### Picture + scaled generic model (SIPP)

```text
image
→ SAM3D
→ MHR → SMPL
→ measured-height calibration
→ anatomical SMPL markers
→ OpenSim ScaleTool
→ scaled generic OpenSim model
→ full SIPP (selected tissue model) → BSIP estimation
→ BSIPs written into the scaled model
```

### SMPL + scaled generic model (SIPP)

```text
SMPL
→ anatomical SMPL markers
→ OpenSim ScaleTool
→ scaled generic OpenSim model
→ full SIPP (selected tissue model) → BSIP estimation
→ BSIPs written into the scaled model
```

Every mode runs SIPP. The direct modes differ from the upload modes only in where the OpenSim model comes from: the generic model scaled to the body surface instead of an uploaded model. The scaled model before SIPP is kept as `outputs/scaled_generic_model.osim`.

## 2. Full SIPP tissue options

The full Picture + OpenSim and SMPL + OpenSim workflows support:

### HIT — default

Uses the existing HIT tissue-estimation workflow followed by SKEL and BSIP processing.

### SOMA

Uses registered SOMA S1 anatomical layers to estimate segment inertial parameters.

### No Internal Tissue Estimation

Uses the outer SMPL body mesh without internal HIT/SOMA compartments.

For SMPL upload mode, SOMA and No Internal Tissue Estimation require an `.npz` that contains the complete fitted geometry/vertices. HIT can also use the parameter-based `.pkl` path.

## 3. Picture reconstruction

Picture workflows start with one front-view RGB image.

The picture service (`picture/service.py`, its own Docker container) runs SAM 3D Body and the MHR-to-SMPL conversion and communicates with the worker over:

```text
gpu_runtime/picture_gpu.sock
```

It needs an NVIDIA GPU: SAM 3D Body runs only on CUDA. Without one, the Picture modes are switched off.

The resulting SMPL representation is copied into the corresponding job input directory for downstream processing.

## 4. MHR → SMPL

SAM3D produces an MHR-based representation. Downstream SIPP processing requires SMPL-compatible geometry, so the MHR output is fitted/converted to SMPL.

The conversion produces the fitted SMPL representation, mesh, and metrics used by later stages.

The SMPL topology used by the project contains 6890 vertices.

MHR-to-SMPL is an approximation rather than a lossless conversion.

## 5. Measured-height calibration

Single-image reconstruction does not provide a reliable absolute body scale. Picture workflows therefore require measured height.

The pipeline reads the reconstructed canonical SMPL height and computes:

```text
height_scale_factor = requested_height_m / canonical_height_m
```

The fitted body is scaled to the requested physical height before the downstream full-SIPP or direct-OpenSim path continues.

## 6. HIT path

The HIT branch estimates participant-specific internal tissue geometry from SMPL and gender-specific HIT models.

The resulting geometry is used together with the skeletal/body representation for segment-level inertial estimation.

Picture-derived HIT models use participant hull arms in the final OpenSim-writing stage; uploaded SMPL/SIPP models retain the existing model arms.

## 7. SKEL fitting and validation

The full SIPP workflow fits SKEL to the participant body surface.

Before BSIP estimation, the pipeline performs SMPL–SKEL alignment checks including quantities such as:

```text
centroid difference
body-extent ratios
principal-axis agreement
surface-distance metrics
```

The purpose is to detect large scale/coordinate/fitting failures before inertial parameters are written to OpenSim.

In the HIT and SMPL pipelines, `estimate_bsip.py` then:

1. **removes the remaining offset between skin and skeleton:** SMPL and SKEL skins share their vertices, so SKEL is moved by their mean difference over trunk and legs. The fit can stop several millimetres short, which would shift the center of mass of every segment;
2. **clips the HIT tissues to the skin** (`clip_mesh.py`, HIT only): fat, lean tissue and bone are intersected with the skin using [manifold3d](https://github.com/elalish/manifold), because Blender can lose tissue when a mesh intersects itself. These tissues are also cut into segments with manifold3d; skin and SKEL bones are cut with Blender. Broken shells are dropped; the job stops if they hold more than 2 % of the tissue volume;
3. **adjusts the cut planes next to the arms** (`adjust_arm_planes` in `segment.py`): shoulder, forearm, hand and thigh planes are turned as little as possible so that trunk and thigh skin stays out of the arms, even when they hang close to the body;
4. **removes stray pieces** of other body parts from the arms and feet after cutting.

## 8. SOMA integration

The SOMA implementation uses the fixed SOMA S1 T-pose anatomical template and participant-specific geometry.

The key steps are:

1. load the participant's fitted SKEL result;
2. copy the fitted shape/scale/translation parameters;
3. set SKEL pose parameters to zero to create a neutral participant representation;
4. compute participant neutral SKEL joints;
5. register the fixed SOMA S1 anatomy to those joints;
6. transform the SOMA skin, muscle, and skeleton layers into participant space;
7. segment the registered tissues into body regions;
8. estimate segment mass, center of mass, and inertia;
9. validate the resulting BSIPs;
10. write the personalized values into OpenSim.

Using the neutral-SKEL representation keeps the SOMA segmentation aligned to a stable anatomical pose instead of segmenting the posed SKEL output.

## 9. SOMA + hull arms for image-derived models

For SAM3D-derived SOMA models, the implementation combines:

```text
SOMA trunk/lower-body BSIPs
+
participant-specific outer-hull humerus/ulna/hand BSIPs
```

The sources are merged before one final normalization to the user-provided total body mass.

This keeps participant-specific upper-limb information while using SOMA anatomical tissue information for the other supported regions.

## 10. Body-frame conversion

`estimate_bsip` returns CoM and inertia in the SKEL/SMPL body frames (X left, Y up, Z forward). OpenSim body frames are X forward, Y up, Z right. `hull_bsip_to_opensim` in `reference/src/opensim/opensim_utils.py` therefore converts **every** hull-derived segment with `skel_to_opensim_bsip` before writing:

```text
CoM_opensim = R · CoM_skel
I_opensim   = R · I_skel · Rᵀ
```

For pelvis, torso, legs and feet:

```text
(x, y, z) → (z, y, -x)
```

SKEL arms are in a T-pose (arm along ±X) while OpenSim arms hang down (arm along -Y), so the arm segments use:

```text
right arm: (x, y, z) → (z,  x,  y)
left arm:  (x, y, z) → (z, -x, -y)
```

All matrices are proper rotations (det = +1), so the inertia tensors stay valid.

When `arms_from_hull=False`, the arm BSIPs of the uploaded OpenSim model are kept (they are already in the OpenSim frame).

This follows the upstream SIPP erratum (<https://github.com/gambimar/sipp/blob/main/ERRATA.md>, Nov 2026). It replaced an earlier arm-only correction. That correction left the pelvis/torso/leg CoM and inertia rotated by 90°, and its arm matrix was a reflection rather than a rotation. Segment masses were never affected.

Frame sanity check (needs OpenSim; run from `reference/`):

```bash
python tests/test_composite_bsip.py
python scripts/bodyscan/verify_bsip_frames.py
```

## 11. No Internal Tissue Estimation

The no-tissue branch uses the outer SMPL body surface rather than HIT or SOMA tissue layers.

It estimates segment inertial properties from the body hull using the corresponding density/segmentation workflow and writes the resulting values to OpenSim.

This mode is useful as a comparison showing the effect of internal tissue estimation.

## 12. BSIP estimation and validation

BSIP means Body Segment Inertial Parameters.

The main quantities are:

```text
segment mass
center of mass (CoM)
inertia tensor
```

Before OpenSim writing, validation checks that values are finite and physically valid, including positive mass and valid principal inertia.

The user-supplied total body mass is used to normalize the generated segment masses/inertias where required.

## 13. Full-SIPP OpenSim personalization

Full SIPP modes use the OpenSim model uploaded by the user.

The generated BSIPs are mapped to OpenSim bodies and written into a participant-specific model. Validation checks the final model and the resulting total mass.

Typical final output:

```text
outputs/personalized_model.osim
```

## 14. Direct OpenSim scaling

The direct modes use a generic OpenSim reference model, scaled to the body surface, rather than an uploaded model. SIPP then writes its BSIPs into the scaled model.

### 14.1 Marker placement

Markers are not manually clicked or detected on the body.

The project contains a predefined mapping between Vicon/OpenSim-style anatomical marker names and SMPL anatomical landmarks/vertex indices:

```text
reference/scripts/smpl_generic/vicon_smpl_mapping.py
```

Examples include:

```text
RSHO / LSHO       shoulders
RASI / LASI       ASIS
RPSI / LPSI       PSIS
RKNE / LKNE       lateral knees
RANK / LANK       lateral ankles
RHEE / LHEE       heels
RTOE / LTOE       toes
```

The participant's SMPL mesh provides the 3-D coordinates of those fixed vertices.

### 14.2 TRC generation

The marker coordinates are written to:

```text
outputs/direct_scale/static.trc
```

The same static marker set is represented across a short time range because OpenSim `ScaleTool` expects marker trajectory input.

### 14.3 OpenSim Python API

The direct scaler uses OpenSim 4.6 through:

```text
/opt/opensim-env/bin/python
```

The generated script uses:

```python
opensim.Model(...)
opensim.ScaleTool(...)
scale_tool.getModelScaler()
model_scaler.processModel(...)
```

The generic model is:

```text
reference/data/resources/unscaled_generic.osim
```

The scaling setup is based on:

```text
reference/scripts/smpl_generic/setup_scale.xml
```

Marker aliases adapt the setup's marker names to the names generated from the SMPL mapping.

OpenSim then compares participant marker distances with the generic model's corresponding measurements and computes the segment scale factors.

| Segments | Measured distance |
|---|---|
| torso | shoulder – PSIS |
| pelvis | ASIS – ASIS |
| thigh, patella | ASIS – knee |
| shank, talus | knee – ankle |
| foot | heel – toe |
| upper arm, forearm, hand | elbow – wrist |

The whole arm uses one factor, because the SMPL shoulder landmark does not match the model's shoulder marker and cannot be used to measure the upper arm.

### 14.4 Direct outputs

```text
personalized_model.osim
body_hull.obj
direct_scaling_preview.svg
direct_scale/static.trc
direct_scale/scale_factors.xml
direct_scale/opensim_scale.log
```

## 15. SMPL `.pkl` and `.npz` compatibility

Direct scaling accepts:

```text
.npz with vertices
.pkl containing vertices
parameter-only .pkl that can be reconstructed with the project SMPL model
```

For parameter-only PKL, the implementation reads shape, pose, root orientation, and translation parameters and reconstructs the standard SMPL body surface.

A 63-value body pose is converted to the 69-value standard-SMPL body pose by keeping the final two SMPL hand rotations neutral. This is used for body-surface/OpenSim scaling rather than detailed hand-pose reconstruction.

## 16. Picture-mode preview

Picture workflows expose the SAM3D reconstruction preview through the web API/UI:

```text
outputs/step_previews/02_sam3d_reconstruction.png
```

The direct scaler also writes `direct_scaling_preview.svg`, which is currently a technical body-surface/marker preview generated by the worker.

## 17. Validation/evaluation code

Research evaluation utilities live under:

```text
scripts/evaluation/
```

The frontend also contains the current MRIgait and residual benchmark displays. Evaluation results should remain conceptually separate from the production job-processing logic.

## 18. Scientific limitations

Important limitations include:

- monocular body reconstruction ambiguity;
- dependence on measured height for absolute image scale;
- approximation introduced by MHR-to-SMPL conversion;
- error propagation across multi-stage full-SIPP workflows;
- dependence on the correctness of anatomical landmark mappings for direct scaling;
- the planes that cut the body into segments can leave a little tissue out of every segment, for example about 120 ml of thigh fat in one of the photos of the [benchmark](RESULTS.md);
- validation cohorts are research-scale rather than population-level clinical validation.
