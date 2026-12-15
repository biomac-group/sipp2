import type { JobStatus } from "./api";

export type ProcessingStage = {
  label: string;
  state: "done" | "running" | "failed" | "pending";
};

// The worker reports about 30 detailed steps per job (status.json). The page
// shows them grouped into these stages; `match` recognises the detailed steps
// that start or belong to a stage. Steps that match nothing stay in the
// current stage, so adding a worker step cannot break the list.
function stagesFor(job: JobStatus): { label: string; match: RegExp }[] {
  const picture =
    job.mode === "PICTURE_OPENSIM" || job.mode === "PICTURE_DIRECT_OPENSIM";
  const scalesGenericModel =
    job.mode === "PICTURE_DIRECT_OPENSIM" || job.mode === "SMPL_DIRECT_OPENSIM";
  const factor = job.height_scale_factor
    ? ` (x${job.height_scale_factor.toFixed(3)})`
    : "";

  const stages: { label: string; match: RegExp }[] = [];

  if (picture) {
    stages.push(
      {
        label: "Reconstruct body hull using SAM 3D Body",
        match: /picture service|SAM 3D Body|foreground person|reconstruction preview/,
      },
      { label: "Fit SMPL to MHR", match: /MHR|upright body surface/ },
      {
        label: `Scale body surface to measured height${factor}`,
        match: /^Copying reconstruction|^Loading SMPL body surface|^Scaling body surface/,
      }
    );
  }

  if (scalesGenericModel) {
    stages.push({
      label: "Scale generic OpenSim model to body surface",
      match: /anatomical markers|marker preview|eneric OpenSim model/,
    });
  }

  if (job.tissue_model === "hit") {
    stages.push({
      label: "Infer tissues using HIT",
      match: /HIT-compatible|HIT tissue estimation|HIT-fitted/,
    });
  }

  stages.push({
    label: "Fit SKEL to SMPL",
    match: /^Preparing direct SMPL|^Exporting SMPL surface|^Re-fitting SKEL|^SKEL fit|SKEL alignment/,
  });

  if (job.tissue_model === "soma") {
    stages.push({ label: "Register tissues using SOMA", match: /SOMA S1/ });
  }

  stages.push(
    {
      label: "Calculate body segment inertial parameters (BSIPs)",
      match: /^Segment|hull-arm|hull arms/,
    },
    {
      label: "Assemble and validate OpenSim model",
      match: /^Validating BSIP|^Writing BSIPs|^Copying final|^Creating result/,
    }
  );

  return stages;
}

export function processingStages(job: JobStatus): ProcessingStage[] {
  const stages = stagesFor(job);

  // Furthest stage reached; never moves backwards.
  let current = job.steps?.length ? 0 : -1;
  for (const step of job.steps ?? []) {
    stages.forEach((stage, index) => {
      if (index > current && stage.match.test(step)) current = index;
    });
  }

  return stages.map(({ label }, index) => {
    if (job.status === "completed" || index < current) {
      return { label, state: "done" };
    }
    if (index > current) return { label, state: "pending" };
    return { label, state: job.status === "failed" ? "failed" : "running" };
  });
}
