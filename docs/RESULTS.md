# SIPP 2.0 vs SIPP

SIPP 2.0 builds the body from a single photo, where the original SIPP needed a 3D body scan. We compared both against a conventionally scaled OpenSim model with generic segment inertial parameters, the **baseline**.

All models were tested on the same treadmill walking data. The comparison measure is the inverse-dynamics residuals at the pelvis: smaller residuals mean the model's mass distribution fits the measured motion and ground forces better.

| Model | Input | Residual force (% BW) | Residual moment (% BW·h) | vs baseline (force / moment) |
|---|---|---|---|---|
| Baseline: scaled OpenSim model, generic inertial parameters | markers | 8.43 | 3.11 | – |
| **OpenSim model + SIPP** | 3D body scan | 6.88 | 2.49 | **−18.5 % / −19.9 %** |
| **OpenSim model + SIPP 2.0** (*Picture + OpenSim model*) | one photo, front | 7.16 | 2.55 | **−15.1 % / −17.9 %** |
| | one photo, back (180°) | 7.08 | 2.60 | −16.1 % / −16.5 % |
| **SIPP 2.0 without OpenSim model** (*Picture only*) | one photo, front | 7.14 | 2.56 | **−15.3 % / −17.6 %** |
| | one photo, 30° | 7.11 | 2.53 | −15.7 % / −18.5 % |

All rows use the HIT tissue model.

**OpenSim model + SIPP 2.0 scores** about 2 to 3.5 points less than the 3D-scan version, in force and in moment.

**OpenSim model + SIPP scores** −18.5 % / −19.9 % with the 3D scan, the values of the original paper's erratum.

**SIPP 2.0 without OpenSim model scores** practically the same as with an uploaded model. The app scales a generic OpenSim model to the body reconstructed from the photo, so a photo, body mass and height are enough; no marker-based scaling is needed beforehand.

In an earlier run with five of the participants, the force improved about 1–2 points less with SOMA than with HIT. The moment was similar with an uploaded OpenSim model and about 2 points worse without one. HIT is therefore the default.

### Method

- **Participants and trials:** six participants and 31 treadmill trials, 300 s each: level, incline and decline walking at 0.8 and 1.3 m/s.
- **Motion:** for every model, the same joint angles were used: the participants' existing AddBiomechanics inverse kinematics.
- **Baseline:** the scaled AddBiomechanics model.
- **Inverse dynamics, as in the paper's erratum:**
  - joint angles and ground forces low-pass filtered at 15 Hz (2nd-order Butterworth);
  - ground forces cleaned: centre of pressure clamped to ±1.5 m and free torque to ±100 N·m.
- **Metric, as in the paper's `paper_plots.ipynb`:**
  - per frame, the magnitude of the pelvis residual force and moment;
  - the first and last 1000 frames of each trial dropped;
  - all frames of all trials pooled and averaged;
  - normalised by body weight, and by body weight × height for the moment.
- **Photos:** every photo was run through the deployed web app.
- **3D-scan SIPP row:** computed from the erratum's own inverse-dynamics results. Those models keep the arms of the scaled OpenSim model, while SIPP 2.0 takes the arms from the reconstructed body.

# Where to take the picture from

The photos were taken from all around the participant: 0° is the front, 90° the participant's left side, 180° the back and 270° the right side.

Change in residuals vs baseline (force / moment, %), from an earlier run with five of the six participants. These numbers use uncleaned ground forces, which lowers the moment improvement by about three points but not the ranking:

| View | OpenSim model + SIPP 2.0 (HIT) | SIPP 2.0 without OpenSim model (HIT) |
|---|---|---|
| 0° front | −13.2 / −14.2 | −13.4 / −14.6 |
| 30° | −13.9 / −14.7 | −13.8 / −14.9 |
| 45° | −13.6 / −14.7 | −13.1 / −13.5 |
| 60° | −13.5 / −14.2 | −13.2 / −14.4 |
| **90° left side** | **−10.4 / −12.2** | **−9.6 / −10.9** |
| 135° | −13.6 / −13.5 | −13.2 / −13.2 |
| 180° back | −14.4 / −15.0 | −13.8 / −13.6 |
| 225° | −13.9 / −13.5 | −13.4 / −14.8 |
| **270° right side** | **−11.4 / −10.6** | **−12.3 / −12.4** |
| 315° | −13.7 / −15.3 | −13.3 / −14.7 |

**Recommendation: take the photo from the front or front-oblique (0° to 45°), with the whole body in the picture.**

- **Front, oblique and back views** all work about equally well; the differences between them are about one point.
- **Avoid pure side views (90°, 270°).**
  - Their improvement is clearly smaller.
  - They vary most from one photo to the next: two neighbouring side photos differ about seven times as much as two neighbouring front photos.
  - They cause most of the failed jobs. The far arm is hidden, and the reconstruction can give it an implausible mass, which the app's validation rejects.
- **If a job fails** with "principal inertia is not positive", take a photo from a more frontal angle, or submit the same photo again: the reconstruction is not fully deterministic, and in this study every failed job succeeded on a later attempt.
