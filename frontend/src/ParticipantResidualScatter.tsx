import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type ResidualResult = {
  model: string;
  forceBwPercent: number;
  momentBwbhPercent: number;
};

type Props = {
  results: ResidualResult[];
};

const MODEL_LABELS: Record<string, string> = {
  "Generic OpenSim (Baseline)": "Generic",
  "Reference SIPP + HIT": "Reference SIPP + HIT",
  "SIPP + HIT (Reference)": "Reference SIPP + HIT",

  "SMPL + HIT": "SMPL + HIT",
  "SMPL + SOMA": "SMPL + SOMA",

  "SMPL + No Internal Tissue Estimation":
    "SMPL + No Tissue",

  "Picture (Front) + SAM3D + HIT":
    "SAM3D + HIT",

  "Picture (Front) + SAM3D + SOMA":
    "SAM3D + SOMA",
};

const COLORS: Record<string, string> = {
  Generic: "#757575",
  "Reference SIPP + HIT": "#1976d2",
  "SMPL + HIT": "#7b1fa2",
  "SMPL + SOMA": "#ad1457",
  "SMPL + No Tissue": "#607d8b",
  "SAM3D + HIT": "#2e7d32",
  "SAM3D + SOMA": "#00695c",
};

function shortLabel(model: string): string {
  return MODEL_LABELS[model] ?? model;
}

function CustomTooltip({
  active,
  payload,
}: any) {
  if (!active || !payload?.length) {
    return null;
  }

  const point = payload[0].payload;

  return (
    <div
      style={{
        background: "#fff",
        border: "1px solid #ddd",
        borderRadius: 8,
        padding: "8px 10px",
        boxShadow:
          "0 2px 8px rgba(0,0,0,0.08)",
        fontSize: 12,
      }}
    >
      <div
        style={{
          fontWeight: 600,
          marginBottom: 4,
        }}
      >
        {point.fullModel}
      </div>

      <div>
        Force:{" "}
        {point.forceBwPercent.toFixed(3)} BW%
      </div>

      <div>
        Moment:{" "}
        {point.momentBwbhPercent.toFixed(3)} BWBH%
      </div>
    </div>
  );
}

export default function ParticipantResidualScatter({
  results,
}: Props) {
  if (!results.length) {
    return null;
  }

  const data = results.map((result) => {
    const label = shortLabel(result.model);

    return {
      ...result,
      fullModel: result.model,
      label,
      fill: COLORS[label] ?? "#455a64",
    };
  });

  const forces = data.map(
    (row) => row.forceBwPercent
  );

  const moments = data.map(
    (row) => row.momentBwbhPercent
  );

  const minForce = Math.min(...forces);
  const maxForce = Math.max(...forces);

  const minMoment = Math.min(...moments);
  const maxMoment = Math.max(...moments);

  const forceRange = Math.max(
    maxForce - minForce,
    0.1
  );

  const momentRange = Math.max(
    maxMoment - minMoment,
    0.1
  );

  const forcePadding = forceRange * 0.12;
  const momentPadding = momentRange * 0.12;

  return (
    <div
      style={{
        width: "100%",
        height: 420,
      }}
    >
      <ResponsiveContainer>
        <ScatterChart
          margin={{
            top: 25,
            right: 45,
            bottom: 50,
            left: 55,
          }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
          />

          <XAxis
            type="number"
            dataKey="forceBwPercent"
            domain={[
              minForce - forcePadding,
              maxForce + forcePadding,
            ]}
            tick={{
              fontSize: 11,
            }}
            tickFormatter={(value) =>
              Number(value).toFixed(2)
            }
            label={{
              value: "Residual force (BW%)",
              position: "bottom",
              offset: 25,
              fontSize: 12,
            }}
          />

          <YAxis
            type="number"
            dataKey="momentBwbhPercent"
            domain={[
              minMoment - momentPadding,
              maxMoment + momentPadding,
            ]}
            tick={{
              fontSize: 11,
            }}
            tickFormatter={(value) =>
              Number(value).toFixed(2)
            }
            label={{
              value:
                "Residual moment (BWBH%)",
              angle: -90,
              position: "insideLeft",
              offset: -35,
              fontSize: 12,
            }}
          />

          <Tooltip
            content={<CustomTooltip />}
          />

          <Legend
            verticalAlign="top"
            align="center"
            wrapperStyle={{
              fontSize: 11,
              paddingBottom: 15,
            }}
          />

          {data.map((point) => (
            <Scatter
              key={point.model}
              name={point.label}
              data={[point]}
              fill={point.fill}
            />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}
