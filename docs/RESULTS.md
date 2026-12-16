# SIPP 2.0 vs SIPP

SIPP 2.0 builds the body from a single photo, where the original SIPP (Gambietz et al., 2026) needed a 3D body scan. We compared both against a conventionally scaled OpenSim model with generic segment inertial parameters, the **baseline**.

All models were tested on the same treadmill walking data. The comparison measure is the inverse-dynamics residuals at the pelvis: smaller residuals mean the model's mass distribution fits the measured motion and ground forces better.

| Model | Input | Residual force (% BW) | Residual moment (% BW·h) | vs baseline (force / moment) |
|---|---|---|---|---|
| Baseline: scaled OpenSim model, generic inertial parameters | markers | 8.43 | 3.11 | – |
| **OpenSim model + SIPP** | 3D body scan | 6.88 | 2.49 | **−18.5 % / −19.9 %** |
| **OpenSim model + SIPP 2.0** (*Picture + OpenSim model*) | one photo, front | 7.14 | 2.50 | **−15.4 % / −19.6 %** |
| | one photo, back (180°) | 7.08 | 2.58 | −16.0 % / −17.1 % |
| **SIPP 2.0 without OpenSim model** (*Picture only*) | one photo, front | 7.12 | 2.50 | **−15.6 % / −19.7 %** |
| | one photo, 30° | 7.10 | 2.49 | −15.8 % / −19.9 % |

All rows use the HIT tissue model.

**OpenSim model + SIPP 2.0 scores** about 3 points less than the 3D-scan version in force, and nearly the same in moment with a front photo.

**OpenSim model + SIPP scores** −18.5 % / −19.9 % with the 3D scan, the values of the original paper's erratum. Running the same scans through the code of this repository gives −18.5 % / −19.6 %.

**SIPP 2.0 without OpenSim model scores** practically the same as with an uploaded model. The app scales a generic OpenSim model to the body reconstructed from the photo, so a photo, body mass and height are enough; no marker-based scaling is needed beforehand. We did not run Inverse Kinematics with these models, because they are meant for using with pose estimation or IMU data, not marker-based motion capture. Therefore, the "correct" IK results from the scaled OpenSim model were used for all models.

### Method

- **Participants and trials:** six participants and 31 treadmill trials, 300 s each: level, incline and decline walking at 0.8 and 1.3 m/s.
- **Motion:** for every model, the same joint angles were used: the participants' existing AddBiomechanics inverse kinematics.
- **Baseline:** the scaled AddBiomechanics model.
- **Inverse dynamics, as in the paper's erratum:**
  - joint angles and ground forces low-pass filtered at 15 Hz (2nd-order Butterworth);
  - ground forces cleaned: centre of pressure clamped to ±1.5 m and free torque to ±100 N·m.
- **Metric, as in Gambietz et al. (2026):**
  - per frame, the magnitude of the pelvis residual force and moment;
  - the first and last 1000 frames of each trial dropped;
  - all frames of all trials pooled and averaged;
  - normalised by body weight, and by body weight × height for the moment.
- **Photos:** every photo was run through the deployed web app. The inertial parameters and the final models were then computed again from those reconstructions with the code of this repository.
- **3D-scan SIPP row:** computed from the erratum's own inverse-dynamics results. Those models keep the arms of the scaled OpenSim model, while SIPP 2.0 takes the arms from the reconstructed body.

# MRIgait benchmark

The MRIgait benchmark compares the inertial parameters directly with a model built from MRI scans of the same six participants. The values are mean relative errors; smaller is better:

| Model | Mass | Centre of mass | Inertia | Kinetic energy |
|---|---|---|---|---|
| Baseline: scaled OpenSim model | 0.261 | 0.331 | 0.663 | 0.239 |
| OpenSim model + SIPP, 3D scan (paper's erratum) | 0.115 | 0.128 | 0.205 | 0.135 |
| OpenSim model + SIPP, 3D scan (this repository) | 0.114 | 0.129 | 0.184 | 0.134 |
| OpenSim model + SIPP 2.0, front photo | 0.117 | 0.142 | 0.186 | 0.178 |
| OpenSim model + SIPP 2.0, back photo (180°) | 0.095 | 0.138 | 0.185 | 0.150 |
| SIPP 2.0 without OpenSim model, front photo | 0.116 | 0.136 | 0.191 | 0.193 |
| SIPP 2.0 without OpenSim model, 30° photo | 0.111 | 0.137 | 0.188 | 0.181 |

- **Segments compared** for mass, centre of mass and inertia: pelvis, thighs, shanks, torso and feet (each foot as one body). The arms are left out.
- **Kinetic energy:** computed from the same joint angles as above, for 35 trials (level, incline and decline walking).
- **Method:** the benchmark function and settings of the original paper. They reproduce the baseline and 3D-scan rows of its erratum.
- With six participants, small differences between the SIPP variants should not be over-interpreted.

# Best photo angle

The photos were taken from all around the participant: 0° is the front, 90° the participant's left side, 180° the back and 270° the right side.

Change in residuals vs baseline (force / moment, %), for the same six participants and 31 trials as above:

| View | OpenSim model + SIPP 2.0 (HIT) | SIPP 2.0 without OpenSim model (HIT) |
|---|---|---|
| 0° front | −15.5 / −18.9 | −15.6 / −19.9 |
| 30° | −15.8 / −18.8 | −15.7 / −20.2 |
| 45° | −15.7 / −18.6 | −15.5 / −19.5 |
| 60° | −15.5 / −18.2 | −15.4 / −18.6 |
| 90° left side | −15.5 / −16.8 | −15.3 / −18.1 |
| 135° | −15.6 / −16.7 | −15.4 / −19.4 |
| 180° back | −16.1 / −16.2 | −15.8 / −19.3 |
| 225° | −15.7 / −16.2 | −15.2 / −19.8 |
| 270° right side | −15.3 / −15.9 | −15.0 / −18.3 |
| 315° | −15.5 / −17.7 | −15.5 / −19.4 |

The 0°, 30° and 180° values differ slightly from the first table because they come from separate runs of the web app, and the reconstruction is not fully deterministic.

**Recommendation: take the photo from the front or front-oblique (0° to 45°), with the whole body in the picture.**

- **Side views are less reliable.** The far arm is hidden. Two neighbouring side photos of the same person differed about three times as much as two neighbouring front photos: 2.3 against 0.8 points in moment on average, and up to 4.9 points.
- **If a job fails** with "principal inertia is not positive", take a photo from a more frontal angle, or submit the same photo again: the reconstruction is not fully deterministic.

# Beat our results

If you develop a:
- monocular 3D body reconstruction method, or
- method to estimate inertial parameters from a single photo,
you can beat our results. Please contact us, we are happy to collaborate and make the best possible method available to the community.