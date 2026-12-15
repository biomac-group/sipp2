import axios from "axios";

export type Mode =
  | "SMPL_OPENSIM"
  | "SMPL_ONLY"
  | "PICTURE_OPENSIM"
  | "SMPL_DIRECT_OPENSIM"
  | "PICTURE_DIRECT_OPENSIM";

export type ValidationSummary = {
  requested_body_mass_kg?: number | null;
  generated_body_mass_kg?: number | null;
  mass_difference_kg?: number | null;
  mass_difference_percent?: number | null;
  mass_valid?: boolean | null;
  bsip_passed?: boolean | null;
  opensim_passed?: boolean | null;
  valid_segments?: number;
  total_segments?: number;
  fallback_segments?: string[];
  invalid_segments?: string[];
  model_default_segments?: string[];
  opensim_invalid_bodies?: string[];
  nonpositive_principal_inertia_bodies?: string[];
  warnings?: string[];
};

export type JobStatus = {
  job_id: string;
  mode: Mode;
  gender?: "female" | "male";
  body_mass_kg?: number;
  height_m?: number;
  tissue_model?: "soma" | "hit" | "smpl";
  height_scale_factor?: number | null;
  status: string;
  progress: number;
  current_step: string;
  steps: string[];
  created_at?: string;
  updated_at?: string;
  error?: string | null;
  outputs?: Record<string, string>;
  validation_summary?: ValidationSummary | null;
  sam3d_preview_available?: boolean;
};

export async function createJob(params: {
  mode: Mode;
  gender: "female" | "male";
  bodyMassKg: number;
  tissueModel?: "soma" | "hit" | "smpl";
  heightM?: number;
  smplFile?: File | null;
  osimFile?: File | null;
  imageFile?: File | null;

}) {
  const form = new FormData();
  form.append("gender", params.gender);
  form.append("body_mass_kg", String(params.bodyMassKg));

  if (params.heightM !== undefined) {
    form.append("height_m", String(params.heightM));
  }

  form.append("mode", params.mode);
  form.append("tissue_model", params.tissueModel || "hit");

  if (params.smplFile) {
    form.append("smpl_file", params.smplFile);
  }

  if (params.osimFile) {
    form.append("osim_file", params.osimFile);
  }

  if (params.imageFile) {
    form.append("image_file", params.imageFile);
  }

  const response = await axios.post("/api/jobs", form, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return response.data;
}

export type PictureCapabilities = {
  available: boolean;
  state: string | null;
  device: "cuda" | "cpu" | null;
  message: string | null;
};

export async function getCapabilities(): Promise<{
  picture: PictureCapabilities;
}> {
  const response = await axios.get("/api/capabilities");
  return response.data;
}

export async function getJob(jobId: string, token: string): Promise<JobStatus> {
  const response = await axios.get(`/api/jobs/${jobId}`, {
    params: { token },
  });

  return response.data;
}

export async function getLog(jobId: string, token: string): Promise<string> {
  const response = await axios.get(`/api/jobs/${jobId}/logs`, {
    params: { token },
    responseType: "text",
  });

  return response.data;
}

export function sam3dPreviewUrl(
  jobId: string,
  token: string,
  version?: string
) {
  const base =
    `/api/jobs/${jobId}/preview/sam3d?token=${encodeURIComponent(token)}`;

  return version
    ? `${base}&v=${encodeURIComponent(version)}`
    : base;
}

export function downloadUrl(
  jobId: string,
  token: string,
  kind: "model" | "log" | "package"
) {
  return `/api/jobs/${jobId}/download/${kind}?token=${encodeURIComponent(token)}`;
}

export async function deleteJob(jobId: string, token: string) {
  const response = await axios.delete(`/api/jobs/${jobId}`, {
    params: { token },
  });

  return response.data;
}
