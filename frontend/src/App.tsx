import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Chip,
  Container,
  Divider,
  Dialog,
  DialogContent,
  FormControl,
  IconButton,
  FormControlLabel,
  Grid,
  InputAdornment,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Stack,
  Tab,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Tabs,
  TextField,
  Typography,
  LinearProgress,
} from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import DeleteOutlineIcon from "@mui/icons-material/DeleteOutline";
import DownloadIcon from "@mui/icons-material/Download";
import CloseIcon from "@mui/icons-material/Close";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import ExpandLessIcon from "@mui/icons-material/ExpandLess";

import {
  createJob,
  deleteJob,
  downloadUrl,
  getJob,
  getLog,
  sam3dPreviewUrl,
  JobStatus,
  Mode,
  ValidationSummary,
  getCapabilities,
  PictureCapabilities,
} from "./api";
import { allTrialsResidualData } from "./allTrialsResidualData";
import ParticipantResidualScatter from "./ParticipantResidualScatter";
import "./style.css";


type Gender = "female" | "male";
type TissueModel = "soma" | "hit" | "smpl";
type Page = "home" | "processing" | "benchmark";
type Sex = "F" | "M";

type BenchmarkModelName =
  | "Generic OpenSim (Baseline)"
  | "Reference SIPP + HIT"
  | "SMPL + HIT"
  | "SMPL + SOMA"
  | "SMPL + No Internal Tissue Estimation"
  | "Picture (Front) + SAM3D + HIT"
  | "Picture (Front) + SAM3D + SOMA";

const benchmarkModelShortLabels: Record<string, string> = {
  "Generic OpenSim (Baseline)": "Generic",

  "Reference SIPP + HIT": "Reference SIPP + HIT",
  "SMPL + HIT": "SMPL + HIT",
  "SMPL + SOMA": "SMPL + SOMA",
  "SIPP – HIT (Reference)": "SIPP + HIT",
  "SIPP-HIT (Reference)": "SIPP + HIT",

  "SMPL + No Internal Tissue Estimation": "SMPL + No Tissue",
  "SIPP – No Internal Tissue Estimation": "SMPL + No Tissue",
  "SIPP — No Internal Tissue Estimation": "SMPL + No Tissue",

  "Picture (Front) + SAM3D + HIT": "SAM3D + HIT",
  "SAM3D – HIT": "SAM3D + HIT",
  "SAM3D → HIT": "SAM3D + HIT",

  "Picture (Front) + SAM3D + SOMA": "SAM3D + SOMA",
  "SAM3D – SOMA": "SAM3D + SOMA",
  "SIPP — SOMA": "SAM3D + SOMA",
};

const getBenchmarkModelShortLabel = (
  model: string
): string =>
  benchmarkModelShortLabels[model] ?? model;

const getBenchmarkModelDisplayLabel = (
  model: string
): string => {
  const labels: Record<string, string> = {
    "Generic OpenSim (Baseline)":
      "Generic OpenSim (Baseline)",

    "Reference SIPP + HIT":
      "Reference SIPP + HIT",

    "SMPL + HIT":
      "SMPL + HIT",

    "SMPL + SOMA":
      "SMPL + SOMA",
    "SIPP – HIT (Reference)":
      "Reference SIPP + HIT",
    "SIPP-HIT (Reference)":
      "Reference SIPP + HIT",

    "SMPL + No Internal Tissue Estimation":
      "SMPL + No Internal Tissue Estimation",
    "SIPP – No Internal Tissue Estimation":
      "SMPL + No Internal Tissue Estimation",
    "SIPP — No Internal Tissue Estimation":
      "SMPL + No Internal Tissue Estimation",

    "Picture (Front) + SAM3D + HIT":
      "Picture (Front) + SAM3D + HIT",
    "SAM3D – HIT":
      "Picture (Front) + SAM3D + HIT",
    "SAM3D → HIT":
      "Picture (Front) + SAM3D + HIT",

    "Picture (Front) + SAM3D + SOMA":
      "Picture (Front) + SAM3D + SOMA",
    "SAM3D – SOMA":
      "Picture (Front) + SAM3D + SOMA",
    "SIPP — SOMA":
      "Picture (Front) + SAM3D + SOMA",
  };

  return labels[model] ?? model;
};

type ResidualModelResult = {
  model: BenchmarkModelName;
  forceBwPercent: number;
  momentBwbhPercent: number;
  forceReductionPercent: number;
  momentReductionPercent: number;
};

type BenchmarkParticipant = {
  participant: string;
  sex: Sex;
  massKg: number;
  results: ResidualModelResult[];
};

type BenchmarkGroupResult = {
  model: BenchmarkModelName;
  meanForceBwPercent: number;
  meanMomentBwbhPercent: number;
  meanForceReductionPercent: number;
  meanMomentReductionPercent: number;
};

type BenchmarkTrialSelection =
  | "all"
  | 1
  | 2
  | 3
  | 4
  | 5
  | 6;

const benchmarkTrialTabs: {
  value: BenchmarkTrialSelection;
  label: string;
  description: string;
}[] = [
  {
    value: "all",
    label: "All Valid Trials",
    description: "all valid trials",
  },
  {
    value: 1,
    label: "T1 · 1.3 Level",
    description: "Trial 1 · 1.3 m/s level",
  },
  {
    value: 2,
    label: "T2 · 0.8 Level",
    description: "Trial 2 · 0.8 m/s level",
  },
  {
    value: 3,
    label: "T3 · 1.3 Incline",
    description: "Trial 3 · 1.3 m/s incline",
  },
  {
    value: 4,
    label: "T4 · 0.8 Incline",
    description: "Trial 4 · 0.8 m/s incline",
  },
  {
    value: 5,
    label: "T5 · 1.3 Decline",
    description: "Trial 5 · 1.3 m/s decline",
  },
  {
    value: 6,
    label: "T6 · 0.8 Decline",
    description: "Trial 6 · 0.8 m/s decline",
  },
];

const meanValues = (values: number[]): number =>
  values.reduce((sum, value) => sum + value, 0) /
  values.length;

type MriBenchmarkResult = {
  model: string;
  massMrdMean: number;
  massMrdSd: number;
  comMrdMean: number;
  comMrdSd: number;
  inertiaMrdMean: number;
  inertiaMrdSd: number;
};

const mriBenchmarkSummary: MriBenchmarkResult[] = [
  {
    model: "Generic OpenSim (Scaled Baseline)",
    massMrdMean: 26.4617,
    massMrdSd: 10.0219,
    comMrdMean: 58.8988,
    comMrdSd: 4.8271,
    inertiaMrdMean: 33.7393,
    inertiaMrdSd: 14.3416,
  },
  {
    model: "Reference SIPP + HIT",
    massMrdMean: 10.3385,
    massMrdSd: 4.9942,
    comMrdMean: 16.6681,
    comMrdSd: 5.8847,
    inertiaMrdMean: 16.6836,
    inertiaMrdSd: 5.1836,
  },
  {
    model: "SMPL + HIT",
    massMrdMean: 13.0767,
    massMrdSd: 5.0575,
    comMrdMean: 17.5221,
    comMrdSd: 6.2543,
    inertiaMrdMean: 18.5869,
    inertiaMrdSd: 4.0815,
  },
  {
    model: "SMPL + SOMA",
    massMrdMean: 10.2500,
    massMrdSd: 5.0303,
    comMrdMean: 26.7037,
    comMrdSd: 4.0252,
    inertiaMrdMean: 11.5558,
    inertiaMrdSd: 10.3158,
  },
  {
    model: "SMPL + No Internal Tissue Estimation",
    massMrdMean: 13.0232,
    massMrdSd: 4.2352,
    comMrdMean: 17.8383,
    comMrdSd: 3.9559,
    inertiaMrdMean: 21.3689,
    inertiaMrdSd: 3.4870,
  },
  {
    model: "Picture (Front) + SAM3D + HIT",
    massMrdMean: 11.4534,
    massMrdSd: 3.9838,
    comMrdMean: 16.9036,
    comMrdSd: 6.0266,
    inertiaMrdMean: 17.2216,
    inertiaMrdSd: 3.4649,
  },
  {
    model: "Picture (Front) + SAM3D + SOMA",
    massMrdMean: 6.6535,
    massMrdSd: 3.6501,
    comMrdMean: 26.4319,
    comMrdSd: 3.6637,
    inertiaMrdMean: 4.7939,
    inertiaMrdSd: 4.8911,
  },
  {
    model: "Pictures (Front + Back Oblique) + SAM3D + HIT",
    massMrdMean: 10.8808,
    massMrdSd: 4.3151,
    comMrdMean: 16.4885,
    comMrdSd: 5.9119,
    inertiaMrdMean: 16.7040,
    inertiaMrdSd: 3.4584,
  },
  {
    model: "Pictures (Front + Back Oblique) + SAM3D + SOMA",
    massMrdMean: 7.3142,
    massMrdSd: 1.9280,
    comMrdMean: 26.3397,
    comMrdSd: 3.7896,
    inertiaMrdMean: 5.4778,
    inertiaMrdSd: 3.5428,
  },
];

const modeLabels: Record<Mode, string> = {
  SMPL_OPENSIM: "SMPL + OpenSim (SIPP)",
  SMPL_ONLY: "SMPL processing only",
  PICTURE_OPENSIM: "Picture + OpenSim (SIPP)",
  SMPL_DIRECT_OPENSIM: "SMPL + scaled generic model (SIPP)",
  PICTURE_DIRECT_OPENSIM: "Picture + scaled generic model (SIPP)",
};



const benchmarkParticipantMetadata: Record<
  string,
  { sex: Sex; massKg: number }
> = {
  "P01": { sex: "F", massKg: 72.4 },
  "P02": { sex: "M", massKg: 72.2 },
  "P03": { sex: "F", massKg: 64 },
  "P04": { sex: "M", massKg: 88.5 },
  "P05": { sex: "M", massKg: 86.5 },
  "P06": { sex: "F", massKg: 44 },
};

function requiredText(mode: Mode) {
  if (mode === "SMPL_DIRECT_OPENSIM") {
    return "Upload an SMPL body model. The generic OpenSim model is scaled to anatomical markers on the SMPL body surface, then SIPP writes the personalised segment inertial parameters into it. No OpenSim model upload needed.";
  }

  if (mode === "PICTURE_DIRECT_OPENSIM") {
    return "Upload one full-body picture. SAM3D reconstructs the body surface, the generic OpenSim model is scaled to anatomical markers on it, then SIPP writes the personalised segment inertial parameters into it. No OpenSim model upload needed.";
  }

  if (mode === "SMPL_OPENSIM") {
    return "Required: SMPL .pkl or .npz file and OpenSim .osim model";
  }

  if (mode === "SMPL_ONLY") {
    return "Required: SMPL .pkl or .npz file";
  }

  return "Required: image .jpg/.png file and OpenSim .osim model";
}

function formatNumber(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

function FileInput(props: {
  label: string;
  accept: string;
  file: File | null;
  onChange: (file: File | null) => void;
  helperText?: string;
}) {
  return (
    <Card variant="outlined" className="drop-card">
      <CardContent>
        <Stack spacing={1.5} alignItems="center">
          <CloudUploadIcon fontSize="large" />

          <Typography variant="subtitle1" fontWeight={600}>
            {props.label}
          </Typography>

          <Button variant="outlined" component="label">
            Choose file
            <input
              hidden
              type="file"
              accept={props.accept}
              onChange={(event) => {
                props.onChange(event.target.files?.[0] || null);
              }}
            />
          </Button>

          {props.file ? (
            <Chip label={props.file.name} color="primary" variant="outlined" />
          ) : (
            <Typography variant="body2" color="text.secondary">
              Accepted: {props.accept}
            </Typography>
          )}

          {props.helperText && (
            <Typography
              variant="caption"
              color="text.secondary"
              textAlign="center"
            >
              {props.helperText}
            </Typography>
          )}
        </Stack>
      </CardContent>
    </Card>
  );
}

function PipelinePreview() {
  const steps = [
    "Body shape / image input",
    "SMPL body-shape reconstruction",
    "SKEL skeletal shape estimation",
    "HIT tissue estimation",
    "Body segmentation and BSIP estimation",
    "Personalized OpenSim / MSK model",
  ];

  return (
    <Card variant="outlined">
      <CardContent>
        <Typography variant="h6" gutterBottom>
          SIPP Processing Pipeline
        </Typography>

        <Stack spacing={1.2}>
          {steps.map((step, index) => (
            <Box key={step} display="flex" alignItems="center" gap={1}>
              <Chip label={index + 1} size="small" />
              <Typography variant="body2">{step}</Typography>
            </Box>
          ))}
        </Stack>

        <Divider sx={{ my: 2 }} />

        <img
          src="/visabstract.png"
          alt="SIPP visual abstract"
          className="preview-image"
        />
      </CardContent>
    </Card>
  );
}

function HomePage() {
  return (
    <Stack spacing={3}>
      <Card variant="outlined">
        <CardContent>
          <Stack spacing={2}>
            <Box>
              <Typography variant="h4" fontWeight={700} gutterBottom>
                Shape-based Inertial Parameter Personalization
              </Typography>

              <Typography variant="body1" color="text.secondary">
                SIPP creates participant-specific musculoskeletal models by
                incorporating individual body shape into the estimation of body
                segment inertial parameters (BSIPs).
              </Typography>
            </Box>

            <Typography variant="body2" color="text.secondary">
              Conventional musculoskeletal models are commonly scaled using
              body segment lengths and total body mass. SIPP additionally uses
              body shape and estimated internal tissue distribution to obtain
              participant-specific segment mass, center of mass and inertia.
            </Typography>
          </Stack>
        </CardContent>
      </Card>

      <Grid container spacing={2}>
        <Grid item xs={12} md={6}>
          <Card variant="outlined" sx={{ height: "100%" }}>
            <CardContent>
              <Typography variant="h6" fontWeight={600} gutterBottom>
                Picture + OpenSim
              </Typography>

              <Typography variant="body2" color="text.secondary">
                Upload a body image and an OpenSim model. SAM3D reconstructs
                the body, MHR is converted to SMPL, measured height is applied,
                and the complete SIPP pipeline generates a personalized
                OpenSim model.
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card variant="outlined" sx={{ height: "100%" }}>
            <CardContent>
              <Typography variant="h6" fontWeight={600} gutterBottom>
                SMPL + OpenSim
              </Typography>

              <Typography variant="body2" color="text.secondary">
                Upload an existing SMPL body model together with an OpenSim
                model. Image reconstruction is skipped and the SMPL model is
                processed directly through HIT, SKEL, BSIP estimation and
                OpenSim personalization.
              </Typography>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card variant="outlined" sx={{ height: "100%" }}>
            <CardContent>
              <Typography variant="h6" fontWeight={600} gutterBottom>
                SMPL only
              </Typography>

              <Typography variant="body2" color="text.secondary">
                Upload an SMPL .pkl or .npz body model. The generic OpenSim model is scaled directly to anatomical markers on the SMPL body surface. HIT and SKEL are not used.
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      
        <Grid item xs={12} md={6}>
          <Card variant="outlined" sx={{ height: "100%" }}>
            <CardContent>
              <Typography
                variant="h6"
                fontWeight={600}
                gutterBottom
              >
                Picture only
              </Typography>

              <Typography
                variant="body2"
                color="text.secondary"
              >
                Upload one front-view full-body picture. SAM3D reconstructs
                the SMPL body surface, then the generic OpenSim model is
                scaled directly to anatomical surface markers. HIT and SKEL
                are not used.
              </Typography>
            </CardContent>
          </Card>
        </Grid>
</Grid>

      <PipelinePreview />
    </Stack>
  );
}


function SummaryMetric(props: {
  label: string;
  value: string;
  helper?: string;
}) {
  return (
    <Paper variant="outlined" sx={{ p: 1.5, height: "100%" }}>
      <Typography variant="caption" color="text.secondary">
        {props.label}
      </Typography>
      <Typography variant="h6" className="metric-value">
        {props.value}
      </Typography>
      {props.helper && (
        <Typography variant="caption" color="text.secondary">
          {props.helper}
        </Typography>
      )}
    </Paper>
  );
}

function GeneratedModelSummary(props: { summary?: ValidationSummary | null }) {
  const summary = props.summary;

  if (!summary) {
    return (
      <Alert severity="info">
        Model validation summary will appear here when the required processing steps are complete.
      </Alert>
    );
  }

  const fallbackCount = summary.fallback_segments?.length ?? 0;
  const invalidCount = summary.invalid_segments?.length ?? 0;
  const warningCount = summary.warnings?.length ?? 0;
  const passed = Boolean(summary.bsip_passed && summary.opensim_passed);

  return (
    <Stack spacing={2}>
      <Box>
        <Typography variant="subtitle1" fontWeight={600}>
          Generated Model Summary
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Standalone technical validation from this processing job.
        </Typography>
      </Box>

      <Grid container spacing={1.5}>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="Requested body mass"
            value={`${formatNumber(summary.requested_body_mass_kg)} kg`}
          />
        </Grid>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="Generated body mass"
            value={`${formatNumber(summary.generated_body_mass_kg)} kg`}
          />
        </Grid>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="Mass difference"
            value={`${formatNumber(summary.mass_difference_kg, 4)} kg`}
            helper={
              summary.mass_difference_percent === null ||
              summary.mass_difference_percent === undefined
                ? undefined
                : `${formatNumber(summary.mass_difference_percent, 4)}%`
            }
          />
        </Grid>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="BSIP segments validated"
            value={`${summary.valid_segments ?? 0} / ${
              summary.total_segments ?? summary.valid_segments ?? 0
            }`}
          />
        </Grid>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="Fallback segments"
            value={String(fallbackCount)}
          />
        </Grid>
        <Grid item xs={12} sm={6}>
          <SummaryMetric
            label="Technical validation status"
            value={passed ? "Passed" : "Review required"}
          />
        </Grid>
      </Grid>

      {passed && fallbackCount === 0 && invalidCount === 0 && warningCount === 0 ? (
        <Alert severity="success">
          All available BSIP and OpenSim technical validation checks passed.
          This confirms model completeness and mass consistency, but does not
          measure accuracy against participant-specific ground truth.
        </Alert>
      ) : (
        <Stack spacing={1}>
          {summary.fallback_segments && summary.fallback_segments.length > 0 && (
            <Alert severity="warning">
              Fallback segments: {summary.fallback_segments.join(", ")}
            </Alert>
          )}
          {summary.invalid_segments && summary.invalid_segments.length > 0 && (
            <Alert severity="error">
              Invalid BSIP segments: {summary.invalid_segments.join(", ")}
            </Alert>
          )}
          {summary.warnings?.map((warning) => (
            <Alert severity="warning" key={warning}>
              {warning}
            </Alert>
          ))}
        </Stack>
      )}
    </Stack>
  );
}

function JobPanel(props: {
  jobId: string;
  token: string;
  onDeleted: () => void;
}) {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [log, setLog] = useState("");
  const [previewOpen, setPreviewOpen] = useState(false);
  const [logExpanded, setLogExpanded] = useState(false);
  const [stepsExpanded, setStepsExpanded] = useState(false);
  const [summaryExpanded, setSummaryExpanded] = useState(false);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function poll() {
      try {
        const current = await getJob(props.jobId, props.token);

        if (cancelled) return;

        setJob(current);

        if (current.status === "completed" || current.status === "failed") {
          try {
            const logText = await getLog(props.jobId, props.token);

            if (!cancelled) {
              setLog(logText);
            }
          } catch {
            // Log may still be unavailable.
          }

          return;
        }

        window.setTimeout(poll, 2000);
      } catch (err: any) {
        if (!cancelled) {
          setError(
            err?.response?.data?.detail || "Could not read job status."
          );
        }
      }
    }

    poll();

    return () => {
      cancelled = true;
    };
  }, [props.jobId, props.token]);

  async function handleDeleteNow() {
    const confirmed = window.confirm(
      "Are you sure you want to delete all uploaded files and generated results for this job?"
    );

    if (!confirmed) return;

    setDeleting(true);
    setError("");

    try {
      await deleteJob(props.jobId, props.token);
      props.onDeleted();
      alert("Files deleted successfully.");
    } catch (err: any) {
      setError(err?.response?.data?.detail || "Could not delete files.");
    } finally {
      setDeleting(false);
    }
  }

  if (error) {
    return <Alert severity="error">{error}</Alert>;
  }

  if (!job) {
    return (
      <Card variant="outlined">
        <CardContent>
          <Typography>Loading job status...</Typography>
          <LinearProgress sx={{ mt: 2 }} />
        </CardContent>
      </Card>
    );
  }

  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack spacing={2}>
          <Box>
            <Typography variant="h6">Processing Status</Typography>
            <Typography variant="body2" color="text.secondary">
              Job ID: {job.job_id}
            </Typography>
          </Box>

          <Chip
            label={job.status}
            color={isCompleted ? "success" : isFailed ? "error" : "primary"}
            sx={{ width: "fit-content" }}
          />

          <Box>
            <Typography variant="body2" gutterBottom>
              {job.current_step}
            </Typography>

            <LinearProgress variant="determinate" value={job.progress || 0} />

            <Typography variant="caption" color="text.secondary">
              {job.progress || 0}%
            </Typography>
          </Box>

          {["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(job.mode as Mode) &&
            job.sam3d_preview_available && (
              <Box>
                <Typography variant="subtitle2" gutterBottom>
                  3D Body Reconstruction
                </Typography>

                <Typography
                  variant="body2"
                  color="text.secondary"
                  sx={{ mb: 1 }}
                >
                  SAM3D reconstruction generated from the uploaded image.
                </Typography>

                <Box
                  component="img"
                  src={sam3dPreviewUrl(
                    props.jobId,
                    props.token,
                    job.updated_at
                  )}
                  alt="SAM3D body reconstruction"
                  onClick={() => setPreviewOpen(true)}
                  sx={{
                    display: "block",
                    width: "100%",
                    maxHeight: 640,
                    objectFit: "contain",
                    borderRadius: 1,
                    border: "1px solid",
                    borderColor: "divider",
                    cursor: "zoom-in",
                    transition: "opacity 0.2s ease",
                    "&:hover": {
                      opacity: 0.88,
                    },
                  }}
                />

                <Typography
                  variant="caption"
                  color="text.secondary"
                  sx={{ display: "block", mt: 0.75 }}
                >
                  Click image to enlarge
                </Typography>

                <Dialog
                  open={previewOpen}
                  onClose={() => setPreviewOpen(false)}
                  maxWidth="xl"
                  fullWidth
                >
                  <Box
                    sx={{
                      display: "flex",
                      justifyContent: "flex-end",
                      px: 1,
                      pt: 1,
                    }}
                  >
                    <IconButton
                      aria-label="Close image preview"
                      onClick={() => setPreviewOpen(false)}
                    >
                      <CloseIcon />
                    </IconButton>
                  </Box>

                  <DialogContent sx={{ pt: 0 }}>
                    <Box
                      component="img"
                      src={sam3dPreviewUrl(
                        props.jobId,
                        props.token,
                        job.updated_at
                      )}
                      alt="SAM3D body reconstruction full size"
                      sx={{
                        display: "block",
                        width: "100%",
                        height: "auto",
                        maxHeight: "82vh",
                        objectFit: "contain",
                      }}
                    />
                  </DialogContent>
                </Dialog>
              </Box>
            )}

          {job.steps?.length > 0 && (
            <Box>
              <Box
                display="flex"
                alignItems="center"
                justifyContent="space-between"
                gap={2}
                mb={1}
              >
                <Typography variant="subtitle2">
                  Steps
                </Typography>

                {job.steps.length > 4 && (
                  <Button
                    size="small"
                    color="inherit"
                    endIcon={
                      stepsExpanded ? <ExpandLessIcon /> : <ExpandMoreIcon />
                    }
                    onClick={() =>
                      setStepsExpanded((value) => !value)
                    }
                  >
                    {stepsExpanded ? "Show less" : "Show more"}
                  </Button>
                )}
              </Box>

              <Stack spacing={0.8}>
                {(() => {
                  // Collapsed: the newest steps. While processing, the
                  // last step is the one running now.
                  const hidden = stepsExpanded
                    ? 0
                    : Math.max(job.steps.length - 4, 0);
                  const running = ["processing", "queued"].includes(job.status);

                  return job.steps.slice(hidden).map((step, i) => {
                    const index = hidden + i;
                    const isCurrent =
                      running && index === job.steps.length - 1;
                    const failed =
                      job.status === "failed" &&
                      index === job.steps.length - 1;

                    return (
                      <Typography
                        key={index}
                        variant="body2"
                        color={isCurrent ? "text.primary" : undefined}
                        fontWeight={isCurrent ? 600 : undefined}
                      >
                        {isCurrent ? "▶" : failed ? "✗" : "✓"} {step}
                        {isCurrent ? " …" : ""}
                      </Typography>
                    );
                  });
                })()}
              </Stack>

              {!stepsExpanded && job.steps.length > 4 && (
                <Typography
                  variant="caption"
                  color="text.secondary"
                  sx={{
                    display: "block",
                    mt: 1,
                  }}
                >
                  {job.steps.length - 4} earlier steps hidden
                </Typography>
              )}
            </Box>
          )}

          {job.error && <Alert severity="error">{job.error}</Alert>}

          <Divider />

          <Box>
            <Box
              sx={{
                maxHeight: summaryExpanded ? "none" : 285,
                overflow: "hidden",
                position: "relative",
              }}
            >
              <GeneratedModelSummary summary={job.validation_summary} />
            </Box>

            {job.validation_summary && (
              <Box
                sx={{
                  display: "flex",
                  justifyContent: "flex-end",
                  mt: 1,
                }}
              >
                <Button
                  size="small"
                  color="inherit"
                  endIcon={
                    summaryExpanded ? (
                      <ExpandLessIcon />
                    ) : (
                      <ExpandMoreIcon />
                    )
                  }
                  onClick={() =>
                    setSummaryExpanded((value) => !value)
                  }
                >
                  {summaryExpanded ? "Show less" : "Show more"}
                </Button>
              </Box>
            )}
          </Box>

          {isCompleted && (
            <>
              <Divider />

              <Typography variant="subtitle1" fontWeight={600}>
                Downloads
              </Typography>

              <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                <Button
                  variant="contained"
                  startIcon={<DownloadIcon />}
                  href={downloadUrl(props.jobId, props.token, "model")}
                  target="_blank"
                >
                  Download .osim
                </Button>

                <Button
                  variant="outlined"
                  startIcon={<DownloadIcon />}
                  href={downloadUrl(props.jobId, props.token, "log")}
                  target="_blank"
                >
                  Download log
                </Button>

                <Button
                  variant="outlined"
                  startIcon={<DownloadIcon />}
                  href={downloadUrl(props.jobId, props.token, "package")}
                  target="_blank"
                >
                  Download package
                </Button>

                <Button
                  color="error"
                  variant="outlined"
                  startIcon={<DeleteOutlineIcon />}
                  disabled={deleting}
                  onClick={handleDeleteNow}
                >
                  {deleting ? "Deleting..." : "Delete files now"}
                </Button>
              </Stack>

              <Alert severity="info">
                You can delete uploaded files and generated results manually
                after downloading. Otherwise, they will be removed
                automatically after the configured retention period.
              </Alert>
            </>
          )}

          <>
            <Divider />

            <Box
              display="flex"
              alignItems="center"
              justifyContent="space-between"
              gap={2}
            >
              <Box>
                <Typography variant="subtitle1" fontWeight={600}>
                  Processing Log
                </Typography>

                <Typography variant="caption" color="text.secondary">
                  Technical details from this processing job
                </Typography>
              </Box>

              {log && (
                <Button
                  size="small"
                  color="inherit"
                  endIcon={
                    logExpanded ? <ExpandLessIcon /> : <ExpandMoreIcon />
                  }
                  onClick={() => setLogExpanded((value) => !value)}
                >
                  {logExpanded ? "Show less" : "Show more"}
                </Button>
              )}
            </Box>

            {log ? (
              <Box
                component="pre"
                sx={{
                  whiteSpace: "pre-wrap",
                  overflowWrap: "anywhere",
                  background: "#f5f5f5",
                  p: 2,
                  m: 0,
                  borderRadius: 1,
                  maxHeight: logExpanded ? 520 : 110,
                  overflow: "auto",
                  fontSize: 13,
                  transition: "max-height 0.25s ease",
                }}
              >
                {log}
              </Box>
            ) : (
              <Typography variant="body2" color="text.secondary">
                Processing information will appear here when the job starts.
              </Typography>
            )}
          </>
        </Stack>
      </CardContent>
    </Card>
  );
}

function BenchmarkSummaryCard(props: { label: string; value: string }) {
  return (
    <Card variant="outlined" sx={{ height: "100%" }}>
      <CardContent>
        <Typography variant="body2" color="text.secondary">
          {props.label}
        </Typography>
        <Typography variant="h4" fontWeight={700} className="metric-value">
          {props.value}
        </Typography>
      </CardContent>
    </Card>
  );
}

function ResidualChangeChip(props: { value: number }) {
  if (Math.abs(props.value) < 0.0001) {
    return <Chip label="Baseline" size="small" />;
  }

  const isReduction = props.value > 0;

  return (
    <Chip
      label={`${Math.abs(props.value).toFixed(2)}% ${
        isReduction ? "reduction" : "increase"
      }`}
      color={isReduction ? "success" : "warning"}
      size="small"
    />
  );
}

function BenchmarkPage() {
  const [selectedParticipantId, setSelectedParticipantId] =
    useState("P01");

  const [selectedTrial, setSelectedTrial] =
    useState<BenchmarkTrialSelection>("all");

  const activeRows = useMemo(
    () =>
      selectedTrial === "all"
        ? allTrialsResidualData
        : allTrialsResidualData.filter(
            (row) => row.trial === selectedTrial
          ),
    [selectedTrial]
  );

  const activeObservationCount = useMemo(
    () =>
      new Set(
        activeRows.map(
          (row) =>
            `${row.participant}-${row.trial}`
        )
      ).size,
    [activeRows]
  );

  const activeBenchmarkParticipants =
    useMemo<BenchmarkParticipant[]>(() => {
      const participantIds = Array.from(
        new Set(
          activeRows.map(
            (row) => row.participant
          )
        )
      );

      return participantIds.map((participant) => {
        const participantRows = activeRows.filter(
          (row) =>
            row.participant === participant
        );

        const metadata =
          benchmarkParticipantMetadata[participant];

        if (!metadata) {
          throw new Error(
            `Missing benchmark metadata for ${participant}`
          );
        }

        const modelNames = Array.from(
          new Set(
            participantRows.map(
              (row) => row.model
            )
          )
        ) as BenchmarkModelName[];

        const rawResults: ResidualModelResult[] =
          modelNames.map((model) => {
            const modelRows =
              participantRows.filter(
                (row) => row.model === model
              );

            return {
              model,
              forceBwPercent: meanValues(
                modelRows.map(
                  (row) =>
                    row.forceBwPercent
                )
              ),
              momentBwbhPercent: meanValues(
                modelRows.map(
                  (row) =>
                    row.momentBwbhPercent
                )
              ),
              forceReductionPercent: 0,
              momentReductionPercent: 0,
            };
          });

        const generic =
          rawResults.find(
            (result) =>
              result.model ===
              "Generic OpenSim (Baseline)"
          ) || rawResults[0];

        const results =
          rawResults.map((result) => ({
            ...result,

            forceReductionPercent:
              result.model ===
              "Generic OpenSim (Baseline)"
                ? 0
                : (
                    (
                      generic.forceBwPercent -
                      result.forceBwPercent
                    ) /
                    generic.forceBwPercent
                  ) * 100,

            momentReductionPercent:
              result.model ===
              "Generic OpenSim (Baseline)"
                ? 0
                : (
                    (
                      generic.momentBwbhPercent -
                      result.momentBwbhPercent
                    ) /
                    generic.momentBwbhPercent
                  ) * 100,
          }));

        return {
          participant,
          sex: metadata.sex,
          massKg:
            participantRows[0]?.massKg ??
            metadata.massKg,
          results,
        };
      });
    }, [activeRows]);

  const activeBenchmarkGroupSummary =
    useMemo<BenchmarkGroupResult[]>(() => {
      const modelNames = Array.from(
        new Set(
          activeRows.map(
            (row) => row.model
          )
        )
      ) as BenchmarkModelName[];

      const genericByObservation =
        new Map<
          string,
          (typeof activeRows)[number]
        >();

      activeRows.forEach((row) => {
        if (
          row.model ===
          "Generic OpenSim (Baseline)"
        ) {
          genericByObservation.set(
            `${row.participant}-${row.trial}`,
            row
          );
        }
      });

      return modelNames.map((model) => {
        const modelRows = activeRows.filter(
          (row) => row.model === model
        );

        const forceChanges =
          modelRows.map((row) => {
            if (
              model ===
              "Generic OpenSim (Baseline)"
            ) {
              return 0;
            }

            const generic =
              genericByObservation.get(
                `${row.participant}-${row.trial}`
              );

            if (!generic) {
              return 0;
            }

            return (
              (
                generic.forceBwPercent -
                row.forceBwPercent
              ) /
              generic.forceBwPercent
            ) * 100;
          });

        const momentChanges =
          modelRows.map((row) => {
            if (
              model ===
              "Generic OpenSim (Baseline)"
            ) {
              return 0;
            }

            const generic =
              genericByObservation.get(
                `${row.participant}-${row.trial}`
              );

            if (!generic) {
              return 0;
            }

            return (
              (
                generic.momentBwbhPercent -
                row.momentBwbhPercent
              ) /
              generic.momentBwbhPercent
            ) * 100;
          });

        return {
          model,

          meanForceBwPercent: meanValues(
            modelRows.map(
              (row) =>
                row.forceBwPercent
            )
          ),

          meanMomentBwbhPercent: meanValues(
            modelRows.map(
              (row) =>
                row.momentBwbhPercent
            )
          ),

          meanForceReductionPercent:
            meanValues(forceChanges),

          meanMomentReductionPercent:
            meanValues(momentChanges),
        };
      });
    }, [activeRows]);

  const allTrialOverview = useMemo(() => {
    return benchmarkTrialTabs
      .filter((tab) => tab.value !== "all")
      .map((tab) => {
        const trial = tab.value as number;

        const trialRows =
          allTrialsResidualData.filter(
            (row) => row.trial === trial
          );

        const participantCount = new Set(
          trialRows.map((row) => row.participant)
        ).size;

        const modelNames = Array.from(
          new Set(
            trialRows.map((row) => row.model)
          )
        ) as BenchmarkModelName[];

        const modelMeans = modelNames.map(
          (model) => {
            const rows = trialRows.filter(
              (row) => row.model === model
            );

            return {
              model,
              force: meanValues(
                rows.map(
                  (row) => row.forceBwPercent
                )
              ),
              moment: meanValues(
                rows.map(
                  (row) =>
                    row.momentBwbhPercent
                )
              ),
            };
          }
        );

        const bestForce = modelMeans.reduce(
          (best, current) =>
            current.force < best.force
              ? current
              : best
        );

        const bestMoment = modelMeans.reduce(
          (best, current) =>
            current.moment < best.moment
              ? current
              : best
        );

        return {
          trial,
          label: tab.description,
          participantCount,
          bestForce,
          bestMoment,
        };
      });
  }, []);

  const selectedTrialMeta =
    benchmarkTrialTabs.find(
      (tab) => tab.value === selectedTrial
    ) || benchmarkTrialTabs[0];

  const selectedParticipant =
    activeBenchmarkParticipants.find(
      (participant) =>
        participant.participant ===
        selectedParticipantId
    ) || activeBenchmarkParticipants[0];

  const selectedBestForce =
    selectedParticipant.results.reduce(
      (best, current) =>
        current.forceBwPercent <
        best.forceBwPercent
          ? current
          : best
    );

  const selectedBestMoment =
    selectedParticipant.results.reduce(
      (best, current) =>
        current.momentBwbhPercent <
        best.momentBwbhPercent
          ? current
          : best
    );

  const webGroupResult =
    activeBenchmarkGroupSummary.find(
      (result) =>
        result.model === "Picture (Front) + SAM3D + HIT"
    ) || activeBenchmarkGroupSummary[2];

  const genericGroupResult =
    activeBenchmarkGroupSummary.find(
      (result) =>
        result.model === "Generic OpenSim (Baseline)"
    ) || activeBenchmarkGroupSummary[0];

  const somaGroupResult =
    activeBenchmarkGroupSummary.find(
      (result) =>
        result.model ===
        "Picture (Front) + SAM3D + SOMA"
    ) || activeBenchmarkGroupSummary[3];

  const referenceGroupResult =
    activeBenchmarkGroupSummary.find(
      (result) =>
        result.model ===
        "Reference SIPP + HIT"
    ) || activeBenchmarkGroupSummary[1];

  const forceReductionFromMean = (
    result: BenchmarkGroupResult
  ): number => {
    if (
      !genericGroupResult ||
      !result ||
      genericGroupResult.meanForceBwPercent === 0
    ) {
      return 0;
    }

    return (
      (
        genericGroupResult.meanForceBwPercent -
        result.meanForceBwPercent
      ) /
      genericGroupResult.meanForceBwPercent
    ) * 100;
  };

  const momentReductionFromMean = (
    result: BenchmarkGroupResult
  ): number => {
    if (
      !genericGroupResult ||
      !result ||
      genericGroupResult.meanMomentBwbhPercent === 0
    ) {
      return 0;
    }

    return (
      (
        genericGroupResult.meanMomentBwbhPercent -
        result.meanMomentBwbhPercent
      ) /
      genericGroupResult.meanMomentBwbhPercent
    ) * 100;
  };

  const isBestValue = (
    value: number,
    bestValue: number
  ): boolean => Math.abs(value - bestValue) < 0.0001;

  const highlightedMetricStyle = (
    value: number,
    bestValue: number
  ) => ({
    fontWeight: isBestValue(value, bestValue) ? 700 : 400,
    color: isBestValue(value, bestValue)
      ? "success.main"
      : "text.primary",
  });

  return (
    <Stack spacing={3}>
      <Box>
        <Typography variant="h4" fontWeight={700} gutterBottom>
          MRIgait BSIP Benchmark
        </Typography>

        <Typography color="text.secondary">
          Mean Relative Deviation (MRD) against MRI-derived
          participant-specific OpenSim models. Results are mean ± SD
          across six participants. Lower values indicate closer
          agreement with MRI-derived body segment inertial parameters.
        </Typography>
      </Box>

      <Card variant="outlined">
        <CardContent>
          <Typography variant="h6" gutterBottom>
            Mean Relative Deviation
          </Typography>

          <TableContainer>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>Model variant</TableCell>

                  <TableCell align="right">
                    Mass MRD [%]
                  </TableCell>

                  <TableCell align="right">
                    CoM MRD [%]
                  </TableCell>

                  <TableCell align="right">
                    Inertia MRD [%]
                  </TableCell>
                </TableRow>
              </TableHead>

              <TableBody>
                {mriBenchmarkSummary.map((result) => (
                  <TableRow key={result.model} hover>
                    <TableCell>
                      <Typography fontWeight={600}>
                        {result.model}
                      </Typography>
                    </TableCell>

                    <TableCell
                      align="right"
                      sx={highlightedMetricStyle(
                        result.massMrdMean,
                        Math.min(
                          ...mriBenchmarkSummary.map(
                            (row) => row.massMrdMean
                          )
                        )
                      )}
                    >
                      {result.massMrdMean.toFixed(2)} ±{" "}
                      {result.massMrdSd.toFixed(2)}%
                    </TableCell>

                    <TableCell
                      align="right"
                      sx={highlightedMetricStyle(
                        result.comMrdMean,
                        Math.min(
                          ...mriBenchmarkSummary.map(
                            (row) => row.comMrdMean
                          )
                        )
                      )}
                    >
                      {result.comMrdMean.toFixed(2)} ±{" "}
                      {result.comMrdSd.toFixed(2)}%
                    </TableCell>

                    <TableCell
                      align="right"
                      sx={highlightedMetricStyle(
                        result.inertiaMrdMean,
                        Math.min(
                          ...mriBenchmarkSummary.map(
                            (row) => row.inertiaMrdMean
                          )
                        )
                      )}
                    >
                      {result.inertiaMrdMean.toFixed(2)} ±{" "}
                      {result.inertiaMrdSd.toFixed(2)}%
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

      <Alert severity="info">
              Direct SMPL and picture-based pipelines are compared against the
              MRI-derived participant-specific models. Picture (Front) + SAM3D + SOMA
              gives the lowest mean mass and inertia MRD, while Pictures (Front + Back
              Oblique) + SAM3D + HIT gives the lowest mean CoM MRD among the evaluated
              configurations.
            </Alert>

      <Box sx={{ pt: 1 }}>
        <Typography variant="h4" fontWeight={700} gutterBottom>
          Inverse-Dynamics Residual Benchmark
        </Typography>

        <Typography color="text.secondary">
          Generic OpenSim, Reference SIPP + HIT, direct SMPL and
          picture-based SAM3D pipelines were evaluated for {selectedTrialMeta.description}.
          Residual force is normalized by body weight, while residual
          moment is normalized by body weight and body height.
        </Typography>
      </Box>

      <Tabs
        value={selectedTrial}
        onChange={(
          _,
          value: BenchmarkTrialSelection
        ) => setSelectedTrial(value)}
        variant="scrollable"
        scrollButtons="auto"
        aria-label="benchmark trial tabs"
        sx={{
          borderBottom: 1,
          borderColor: "divider",
        }}
      >
        {benchmarkTrialTabs.map((tab) => (
          <Tab
            key={String(tab.value)}
            value={tab.value}
            label={tab.label}
          />
        ))}
      </Tabs>

      <Grid container spacing={2}>
        {selectedTrial === "all" ? (
          <>
            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="Valid observations"
                value={String(activeObservationCount)}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="Participants"
                value={String(
                  activeBenchmarkParticipants.length
                )}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="SAM3D + SOMA force reduction"
                value={`${forceReductionFromMean(
                  somaGroupResult
                ).toFixed(2)}%`}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="SAM3D + SOMA moment reduction"
                value={`${momentReductionFromMean(
                  somaGroupResult
                ).toFixed(2)}%`}
              />
            </Grid>
          </>
        ) : (
          <>
            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="Participants tested"
                value={String(
                  activeBenchmarkParticipants.length
                )}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="SAM3D + HIT force reduction"
                value={`${webGroupResult.meanForceReductionPercent.toFixed(
                  2
                )}%`}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="SAM3D + HIT moment reduction"
                value={`${webGroupResult.meanMomentReductionPercent.toFixed(
                  2
                )}%`}
              />
            </Grid>

            <Grid item xs={12} sm={6} md={3}>
              <BenchmarkSummaryCard
                label="SAM3D + SOMA force reduction"
                value={`${somaGroupResult.meanForceReductionPercent.toFixed(
                  2
                )}%`}
              />
            </Grid>
          </>
        )}
      </Grid>

        <Alert severity="info">
        {selectedTrial === "all" ? (
          <>
            The summary combines 31 valid participant-trial
            observations across all six walking conditions.
            Select an individual trial above to inspect
            participant-level results.
          </>
        ) : (
          <>
            Results are shown for {selectedTrialMeta.description}.
            Relative changes are calculated against Generic
            OpenSim for the same participant and trial.
          </>
        )}
      </Alert>

      <Card variant="outlined">
        <CardContent>
          <Typography variant="h6" gutterBottom>
            {selectedTrial === "all"
              ? "Mean results across valid trial observations"
              : "Mean results across participants"}
          </Typography>

          <TableContainer>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>Model variant</TableCell>
                  <TableCell align="right">
                    Mean residual force
                  </TableCell>
                  <TableCell align="right">
                    Mean residual moment
                  </TableCell>
                  <TableCell align="right">
                    Force change
                  </TableCell>
                  <TableCell align="right">
                    Moment change
                  </TableCell>
                </TableRow>
              </TableHead>

              <TableBody>
                {activeBenchmarkGroupSummary.map((result) => (
                  <TableRow key={result.model} hover>
                    <TableCell>
                      <Typography fontWeight={600}>
                        {result.model}
                      </Typography>
                    </TableCell>

                    <TableCell align="right">
                      {result.meanForceBwPercent.toFixed(3)} BW%
                    </TableCell>

                    <TableCell align="right">
                      {result.meanMomentBwbhPercent.toFixed(3)} BWBH%
                    </TableCell>

                    <TableCell align="right">
                      <ResidualChangeChip
                        value={result.meanForceReductionPercent}
                      />
                    </TableCell>

                    <TableCell align="right">
                      <ResidualChangeChip
                        value={result.meanMomentReductionPercent}
                      />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

      {selectedTrial === "all" && (
        <Card variant="outlined">
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Trial overview
            </Typography>

            <Typography
              variant="body2"
              color="text.secondary"
              sx={{ mb: 2 }}
            >
              Best-performing model for each walking
              condition. Lower residuals are better.
            </Typography>

            <TableContainer>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Trial / condition</TableCell>
                    <TableCell align="right">
                      Participants
                    </TableCell>
                    <TableCell>
                      Best force model
                    </TableCell>
                    <TableCell align="right">
                      Residual force
                    </TableCell>
                    <TableCell>
                      Best moment model
                    </TableCell>
                    <TableCell align="right">
                      Residual moment
                    </TableCell>
                  </TableRow>
                </TableHead>

                <TableBody>
                  {allTrialOverview.map((trial) => (
                    <TableRow key={trial.trial} hover>
                      <TableCell>
                        <Typography fontWeight={600}>
                          {trial.label}
                        </Typography>
                      </TableCell>

                      <TableCell align="right">
                        {trial.participantCount}
                      </TableCell>

                      <TableCell>
                        <Chip
                          label={
                            getBenchmarkModelShortLabel(
                              trial.bestForce.model
                            )
                          }
                          size="small"
                          color="success"
                          variant="outlined"
                        />
                      </TableCell>

                      <TableCell align="right">
                        {trial.bestForce.force.toFixed(3)} BW%
                      </TableCell>

                      <TableCell>
                        <Chip
                          label={
                            getBenchmarkModelShortLabel(
                              trial.bestMoment.model
                            )
                          }
                          size="small"
                          color="success"
                          variant="outlined"
                        />
                      </TableCell>

                      <TableCell align="right">
                        {trial.bestMoment.moment.toFixed(3)} BWBH%
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          </CardContent>
        </Card>
      )}

      {selectedTrial !== "all" && (
        <>
      <Card variant="outlined">
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Participant overview
            </Typography>
  
            <TableContainer>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Participant</TableCell>
                    <TableCell>Sex</TableCell>
                    <TableCell align="right">Mass</TableCell>
                    <TableCell>Best force model</TableCell>
                    <TableCell>Best moment model</TableCell>
                    <TableCell>SOMA force change</TableCell>
                    <TableCell>SOMA moment change</TableCell>
                    <TableCell align="right">Details</TableCell>
                  </TableRow>
                </TableHead>
  
                <TableBody>
                  {activeBenchmarkParticipants.map((participant) => {
                    const bestForce = participant.results.reduce(
                      (best, current) =>
                        current.forceBwPercent < best.forceBwPercent
                          ? current
                          : best
                    );
  
                    const bestMoment = participant.results.reduce(
                      (best, current) =>
                        current.momentBwbhPercent <
                        best.momentBwbhPercent
                          ? current
                          : best
                    );
  
                    const somaResult =
                      participant.results.find(
                        (result) => result.model === "Picture (Front) + SAM3D + SOMA"
                      ) || participant.results[3];
  
                    return (
                      <TableRow
                        key={participant.participant}
                        hover
                      >
                        <TableCell>
                          {participant.participant}
                        </TableCell>
  
                        <TableCell>{participant.sex}</TableCell>
  
                        <TableCell align="right">
                          {participant.massKg.toFixed(1)} kg
                        </TableCell>
  
                        <TableCell>
                          <Chip
                            label={(getBenchmarkModelShortLabel(bestForce.model) ?? bestForce.model)}
                            size="small"
                            color="success"
                            variant="outlined"
                          />
                        </TableCell>
  
                        <TableCell>
                          <Chip
                            label={(getBenchmarkModelShortLabel(bestMoment.model) ?? bestMoment.model)}
                            size="small"
                            color="success"
                            variant="outlined"
                          />
                        </TableCell>
  
                        <TableCell>
                          <ResidualChangeChip
                            value={somaResult.forceReductionPercent}
                          />
                        </TableCell>
  
                        <TableCell>
                          <ResidualChangeChip
                            value={somaResult.momentReductionPercent}
                          />
                        </TableCell>
  
                        <TableCell align="right">
                          <Button
                            size="small"
                            onClick={() =>
                              setSelectedParticipantId(
                                participant.participant
                              )
                            }
                          >
                            View
                          </Button>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </TableContainer>
          </CardContent>
        </Card>
  
        <Card variant="outlined">
          <CardContent>
            <Stack spacing={2.5}>
              <Stack
                direction={{ xs: "column", sm: "row" }}
                spacing={2}
                justifyContent="space-between"
                alignItems={{ xs: "stretch", sm: "center" }}
              >
                <Box>
                  <Typography variant="h6">
                    Participant detail
                  </Typography>
  
                  <Typography
                    variant="body2"
                    color="text.secondary"
                  >
                    Lower residual-force and residual-moment values
                    are better. The lowest value is highlighted.
                  </Typography>
                </Box>
  
                <FormControl size="small" sx={{ minWidth: 160 }}>
                  <InputLabel id="benchmark-participant-label">
                    Participant
                  </InputLabel>
  
                  <Select
                    labelId="benchmark-participant-label"
                    value={selectedParticipant.participant}
                    label="Participant"
                    onChange={(event) =>
                      setSelectedParticipantId(event.target.value)
                    }
                  >
                    {activeBenchmarkParticipants.map((participant) => (
                      <MenuItem
                        key={participant.participant}
                        value={participant.participant}
                      >
                        {participant.participant}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Stack>
  
              <Grid container spacing={1.5}>
                <Grid item xs={12} sm={4}>
                  <SummaryMetric
                    label="Body mass"
                    value={`${selectedParticipant.massKg.toFixed(
                      1
                    )} kg`}
                  />
                </Grid>
  
                <Grid item xs={12} sm={4}>
                  <SummaryMetric
                    label="Lowest residual force"
                    value={getBenchmarkModelDisplayLabel(selectedBestForce.model)}
                  />
                </Grid>
  
                <Grid item xs={12} sm={4}>
                  <SummaryMetric
                    label="Lowest residual moment"
                    value={getBenchmarkModelDisplayLabel(selectedBestMoment.model)}
                  />
                </Grid>
              </Grid>
  
              <TableContainer>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Model variant</TableCell>
                      <TableCell align="right">
                        Residual force
                      </TableCell>
                      <TableCell align="right">
                        Force change
                      </TableCell>
                      <TableCell align="right">
                        Residual moment
                      </TableCell>
                      <TableCell align="right">
                        Moment change
                      </TableCell>
                    </TableRow>
                  </TableHead>
  
                  <TableBody>
                    {selectedParticipant.results.map((result) => (
                      <TableRow key={result.model} hover>
                        <TableCell>
                          <Typography fontWeight={600}>
                            {result.model}
                          </Typography>
                        </TableCell>
  
                        <TableCell
                          align="right"
                          sx={highlightedMetricStyle(
                            result.forceBwPercent,
                            selectedBestForce.forceBwPercent
                          )}
                        >
                          {result.forceBwPercent.toFixed(3)} BW%
                        </TableCell>
  
                        <TableCell align="right">
                          <ResidualChangeChip
                            value={result.forceReductionPercent}
                          />
                        </TableCell>
  
                        <TableCell
                          align="right"
                          sx={highlightedMetricStyle(
                            result.momentBwbhPercent,
                            selectedBestMoment.momentBwbhPercent
                          )}
                        >
                          {result.momentBwbhPercent.toFixed(3)} BWBH%
                        </TableCell>
  
                        <TableCell align="right">
                          <ResidualChangeChip
                            value={result.momentReductionPercent}
                          />
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
  
  
              <Box
                sx={{
                  mt: 1,
                  p: 2,
                  border: "1px solid",
                  borderColor: "divider",
                  borderRadius: 2,
                }}
              >
                <Typography variant="h6" gutterBottom>
                  Residual force vs residual moment
                </Typography>
  
                <Typography
                  variant="body2"
                  color="text.secondary"
                  sx={{ mb: 1 }}
                >
                  Lower-left indicates better performance. Axis ranges adapt
                  to the selected participant.
                </Typography>
  
                <ParticipantResidualScatter
                  results={selectedParticipant.results}
                />
              </Box>
  
              <Alert severity="info">
                Force normalization: residual force divided by
                body weight. Moment normalization: residual moment
                divided by body weight and body height. Results are
                calculated for {selectedTrialMeta.description}. Only time
                points covered by the available GRF recording are included.
              </Alert>
            </Stack>
          </CardContent>
        </Card>
        </>
      )}
    </Stack>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState<Page>("home");
  const [mode, setMode] = useState<Mode>("SMPL_OPENSIM");
  const [gender, setGender] = useState<Gender>("female");
  const [bodyMassKg, setBodyMassKg] = useState("70");
  const [heightM, setHeightM] = useState("1.70");
  const [tissueModel, setTissueModel] =
    useState<TissueModel>("hit");

  const [smplFile, setSmplFile] = useState<File | null>(null);
  const [osimFile, setOsimFile] = useState<File | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);

  const [privacyAccepted, setPrivacyAccepted] = useState(false);
  const [deleteAfterDownload] = useState(false);

  const [jobId, setJobId] = useState("");
  const [accessToken, setAccessToken] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");

  // Whether this server can run the Picture modes (picture service set up),
  // and on which device. null until the first answer arrives.
  const [pictureCaps, setPictureCaps] =
    useState<PictureCapabilities | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function refresh() {
      try {
        const caps = await getCapabilities();
        if (!cancelled) setPictureCaps(caps.picture);
      } catch {
        if (!cancelled) {
          setPictureCaps({
            available: false,
            state: "unknown",
            device: null,
            message: "Could not ask the server whether Picture modes are available.",
          });
        }
      }
    }

    refresh();
    const timer = window.setInterval(refresh, 30000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  const pictureMode = ["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode);
  const pictureAvailable = Boolean(pictureCaps?.available);

const canSubmit = useMemo(() => {
    const parsedBodyMassKg = Number(bodyMassKg);
    const parsedHeightM = Number(heightM);

    const validBodyMass =
      Number.isFinite(parsedBodyMassKg) &&
      parsedBodyMassKg >= 20 &&
      parsedBodyMassKg <= 300;

    const validHeight =
      !["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode) ||
      (Number.isFinite(parsedHeightM) &&
        parsedHeightM >= 1.2 &&
        parsedHeightM <= 2.3);

    if (
      !privacyAccepted ||

      submitting ||
      !validBodyMass ||
      !validHeight ||
      (pictureMode && !pictureAvailable)
    ) {
      return false;
    }

    if (mode === "SMPL_DIRECT_OPENSIM") {
      return Boolean(smplFile);
    }

    if (mode === "PICTURE_DIRECT_OPENSIM") {
      return Boolean(imageFile);
    }

    if (mode === "SMPL_OPENSIM") {
      return Boolean(smplFile && osimFile);
    }

    if (mode === "SMPL_ONLY") {
      return Boolean(smplFile);
    }

    if (mode === "PICTURE_OPENSIM") {
      return Boolean(imageFile && osimFile);
    }

    return false;
  }, [
    privacyAccepted,

    submitting,
    pictureMode,
    pictureAvailable,
    mode,
    bodyMassKg,
    heightM,
    smplFile,
    osimFile,
    imageFile,
  ]);

  async function handleSubmit() {
    const parsedBodyMassKg = Number(bodyMassKg);
    const parsedHeightM = Number(heightM);

    if (
      !Number.isFinite(parsedBodyMassKg) ||
      parsedBodyMassKg < 20 ||
      parsedBodyMassKg > 300
    ) {
      setSubmitError("Please enter a body mass between 20 and 300 kg.");
      return;
    }

    if (
      ["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode) &&
      (!Number.isFinite(parsedHeightM) ||
        parsedHeightM < 1.2 ||
        parsedHeightM > 2.3)
    ) {
      setSubmitError("Please enter a height between 1.20 and 2.30 m.");
      return;
    }

    if (
      ["SMPL_OPENSIM", "SMPL_DIRECT_OPENSIM"].includes(mode) &&
      smplFile &&
      smplFile.name.toLowerCase().endsWith(".pkl") &&
      tissueModel !== "hit"
    ) {
      setSubmitError(
        "SIPP – SOMA and SMPL + No Internal Tissue Estimation require an SMPL .npz file containing the complete fitted geometry. Please upload the corresponding .npz file or select SIPP – HIT."
      );
      return;
    }

    setSubmitting(true);
    setSubmitError("");
    setJobId("");
    setAccessToken("");

    try {
      const response = await createJob({
        mode,
        gender,
        bodyMassKg: parsedBodyMassKg,
        tissueModel,
        heightM:
          ["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode)
            ? parsedHeightM
            : undefined,
        smplFile,
        osimFile,
        imageFile,

      });

      setJobId(response.job_id);
      setAccessToken(response.access_token);
    } catch (err: any) {
      setSubmitError(
        err?.response?.data?.detail || "Could not create processing job."
      );
    } finally {
      setSubmitting(false);
    }
  }

  function resetJob() {
    setJobId("");
    setAccessToken("");
    setSubmitError("");
  }

  return (
    <Container maxWidth="lg" sx={{ py: 4 }}>
      <Stack spacing={3}>
        <Box>
          <Typography variant="h3" fontWeight={700}>
            SIPP Web App
          </Typography>

          <Typography variant="h6" color="text.secondary">
            Shape-based Inertial Parameter Personalization for OpenSim models
          </Typography>
        </Box>

        <Paper variant="outlined">
          <Tabs
            value={activePage}
            onChange={(_, value: Page) => setActivePage(value)}
            aria-label="SIPP application pages"
          >
            <Tab label="Home" value="home" />
            <Tab label="Create Job" value="processing" />
            <Tab label="Benchmark Results" value="benchmark" />
          </Tabs>
        </Paper>

        {activePage === "home" ? (
          <HomePage />
        ) : activePage === "benchmark" ? (
          <BenchmarkPage />
        ) : (
          <Grid container spacing={3}>
            <Grid item xs={12} md={6}>
              <Card variant="outlined">
                <CardContent>
                  <Stack spacing={2.5}>
                    <Box>
                      <Typography variant="h5" gutterBottom>
                        Create Processing Job
                      </Typography>

                      <Typography variant="body2" color="text.secondary">
                        {requiredText(mode)}
                      </Typography>
                    </Box>

                    <FormControl fullWidth>
                      <InputLabel id="mode-label">Input mode</InputLabel>

                      <Select
                        labelId="mode-label"
                        value={mode}
                        label="Input mode"
                        disabled={submitting}
                        onChange={(event) => {
                          setMode(event.target.value as Mode);
                          setJobId("");
                          setAccessToken("");
                          setSubmitError("");
                        }}
                      >
                        <MenuItem value="SMPL_OPENSIM">
                          {modeLabels.SMPL_OPENSIM}
                        </MenuItem>

                        <MenuItem
                          value="PICTURE_OPENSIM"
                          disabled={!pictureAvailable}
                        >
                          {modeLabels.PICTURE_OPENSIM}
                          {pictureCaps && !pictureAvailable
                            ? " (not available on this server)"
                            : pictureCaps?.device === "cpu"
                              ? " (CPU only: slow)"
                              : ""}
                        </MenuItem>

                        <MenuItem value="SMPL_DIRECT_OPENSIM">
                          {modeLabels.SMPL_DIRECT_OPENSIM}
                        </MenuItem>

                        <MenuItem
                          value="PICTURE_DIRECT_OPENSIM"
                          disabled={!pictureAvailable}
                        >
                          {modeLabels.PICTURE_DIRECT_OPENSIM}
                          {pictureCaps && !pictureAvailable
                            ? " (not available on this server)"
                            : pictureCaps?.device === "cpu"
                              ? " (CPU only: slow)"
                              : ""}
                        </MenuItem>
                      </Select>
                    </FormControl>

                    {pictureMode && pictureCaps && !pictureAvailable && (
                      <Alert severity="warning">
                        Picture modes are unavailable on this server.{" "}
                        {pictureCaps.state === "downloading"
                          ? "The picture service is still downloading its model weights; try again in a few minutes."
                          : pictureCaps.message}
                      </Alert>
                    )}

                    {pictureMode && pictureAvailable && pictureCaps?.device === "cpu" && (
                      <Alert severity="info">
                        This server has no GPU, so the image reconstruction
                        (SAM3D and MHR-to-SMPL) runs on the CPU. It works, but
                        it is slow: expect 10 minutes or more for this step.
                      </Alert>
                    )}

                    <Grid container spacing={2}>
                      <Grid
                        item
                        xs={12}
                        sm={
                          ["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode)
                            ? 4
                            : 6
                        }
                      >
                        <FormControl fullWidth required>
                          <InputLabel id="gender-label">Gender</InputLabel>

                          <Select
                            labelId="gender-label"
                            value={gender}
                            label="Gender"
                            disabled={submitting}
                            onChange={(event) => {
                              setGender(event.target.value as Gender);
                            }}
                          >
                            <MenuItem value="female">Female</MenuItem>
                            <MenuItem value="male">Male</MenuItem>
                          </Select>
                        </FormControl>
                      </Grid>

                      <Grid
                        item
                        xs={12}
                        sm={
                          ["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode)
                            ? 4
                            : 6
                        }
                      >
                        <TextField
                          fullWidth
                          required
                          label="Body mass"
                          type="number"
                          value={bodyMassKg}
                          disabled={submitting}
                          onChange={(event) => {
                            setBodyMassKg(event.target.value);
                          }}
                          inputProps={{
                            min: 20,
                            max: 300,
                            step: 0.1,
                          }}
                          InputProps={{
                            endAdornment: (
                              <InputAdornment position="end">kg</InputAdornment>
                            ),
                          }}
                        />
                      </Grid>

                      {["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode) && (
                        <Grid item xs={12} sm={4}>
                          <TextField
                            fullWidth
                            required
                            label="Height"
                            type="number"
                            value={heightM}
                            disabled={submitting}
                            onChange={(event) => {
                              setHeightM(event.target.value);
                            }}
                            inputProps={{
                              min: 1.2,
                              max: 2.3,
                              step: 0.01,
                            }}
                            InputProps={{
                              endAdornment: (
                                <InputAdornment position="end">m</InputAdornment>
                              ),
                            }}
                          />
                        </Grid>
                      )}
                    </Grid>

                    {mode !== "SMPL_ONLY" && (
                    <Box
                      sx={{
                        border: "1px solid",
                        borderColor: "divider",
                        borderRadius: 2,
                        p: 2,
                      }}
                    >
                      <Typography
                        variant="h6"
                        fontWeight={600}
                        gutterBottom
                      >
                        Advanced options
                      </Typography>

                      <FormControl fullWidth>
                        <InputLabel id="tissue-model-label">
                          Internal tissue estimation
                        </InputLabel>

                        <Select
                          labelId="tissue-model-label"
                          value={tissueModel}
                          label="Internal tissue estimation"
                          disabled={submitting}
                          onChange={(event) => {
                            setTissueModel(
                              event.target.value as TissueModel
                            );
                          }}
                        >
                          <MenuItem value="hit">
                            SIPP – HIT (Default)
                          </MenuItem>

                          <MenuItem value="soma">
                            SIPP – SOMA
                          </MenuItem>

                          <MenuItem value="smpl">
                            SMPL + No Internal Tissue Estimation
                          </MenuItem>
                        </Select>
                      </FormControl>

                      <Typography
                        variant="caption"
                        color="text.secondary"
                        sx={{ mt: 1, display: "block" }}
                      >
                        Selected processing model: {tissueModel}
                      </Typography>
                    </Box>
                  )}

                  {(
                      mode === "SMPL_OPENSIM" ||
                      mode === "SMPL_ONLY" ||
                      mode === "SMPL_DIRECT_OPENSIM"
                    ) && (
                      <FileInput
                        label="SMPL file"
                        accept=".pkl,.npz"
                        file={smplFile}
                        onChange={setSmplFile}
                        helperText={
                          ["SMPL_OPENSIM", "SMPL_DIRECT_OPENSIM"].includes(mode) && tissueModel !== "hit"
                            ? "SOMA / No Internal Tissue Estimation require .npz · .pkl is supported with HIT · Maximum size: 200 MB"
                            : "Accepted: .pkl or .npz · Maximum size: 200 MB"
                        }
                      />
                    )}

                    {(mode === "SMPL_OPENSIM" ||
                      mode === "PICTURE_OPENSIM") && (
                      <FileInput
                        label="OpenSim model"
                        accept=".osim"
                        file={osimFile}
                        onChange={setOsimFile}
                        helperText="Maximum size: 50 MB"
                      />
                    )}

                    {["PICTURE_OPENSIM", "PICTURE_DIRECT_OPENSIM"].includes(mode) && (
                      <Box
                        sx={{
                          border: "1px solid",
                          borderColor: "divider",
                          borderRadius: 2,
                          p: 2,
                        }}
                      >
                        <Typography variant="h6" fontWeight={600} gutterBottom>
                          Picture guidelines
                        </Typography>

                        <Grid container spacing={2} alignItems="flex-start">
                          <Grid item xs={12} md={7}>
                            <Stack spacing={1.5}>
                              <Typography variant="body2">
                                Upload one front-view, full-body photo in a
                                clear T-pose.
                              </Typography>

                              <Typography variant="body2" color="text.secondary">
                                • Face directly toward the camera
                                <br />
                                • Keep both arms straight out at shoulder height
                                <br />
                                • Keep your full body visible from head to feet
                                <br />
                                • Use good, even lighting and a plain background
                                <br />
                                • Wear fitted clothing if possible
                              </Typography>

                              <Alert severity="warning">
                                Avoid side views, bent arms, loose clothing,
                                mirror selfies, heavy shadows, or cropped body
                                parts.
                              </Alert>
                            </Stack>
                          </Grid>

                          <Grid item xs={12} md={5}>
                            <Box
                              component="img"
                              src="/sample_pose.png"
                              alt="Example front-view T-pose"
                              sx={{
                                display: "block",
                                width: "100%",
                                maxHeight: 280,
                                objectFit: "contain",
                                borderRadius: 2,
                                bgcolor: "grey.50",
                              }}
                            />
                            <Typography
                              variant="caption"
                              color="text.secondary"
                              sx={{
                                display: "block",
                                textAlign: "center",
                                mt: 0.75,
                              }}
                            >
                              Example of a valid input pose
                            </Typography>
                          </Grid>
                        </Grid>

                        <Box sx={{ mt: 2 }}>
                          <FileInput
                            label="Picture"
                            accept=".jpg,.jpeg,.png"
                            file={imageFile}
                            onChange={setImageFile}
                            helperText="Accepted: .jpg, .jpeg or .png · Maximum size: 25 MB"
                          />
                        </Box>
                      </Box>
                    )}

                    <Alert severity="info">
                      <strong>Data protection notice:</strong> Uploaded files are
                      used only for model generation and are deleted automatically
                      after 14 days.
                    </Alert>

                    <FormControlLabel
                      control={
                        <Checkbox
                          checked={privacyAccepted}
                          onChange={(event) =>
                            setPrivacyAccepted(event.target.checked)
                          }
                        />
                      }
                      label="I understand that uploaded body/model files will be processed temporarily for model generation."
                    />

                    {submitError && (
                      <Alert severity="error">{submitError}</Alert>
                    )}

                    <Button
                      variant="contained"
                      size="large"
                      disabled={!canSubmit}
                      onClick={handleSubmit}
                    >
                      {submitting ? "Submitting..." : "Start processing"}
                    </Button>
                  </Stack>
                </CardContent>
              </Card>
            </Grid>

            <Grid item xs={12} md={6}>
              <Stack spacing={3}>
                {jobId && accessToken && (
                  <JobPanel
                    jobId={jobId}
                    token={accessToken}
                    onDeleted={resetJob}
                  />
                )}

              </Stack>
            </Grid>
          </Grid>
        )}
      </Stack>
    </Container>
  );
}
