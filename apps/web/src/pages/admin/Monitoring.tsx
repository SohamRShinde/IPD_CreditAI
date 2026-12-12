import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, ErrorBox, Loading, PageHeader, Seg, Stat } from "../../components/ui";
import { fixed, pct } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface Mon {
  production_model: string; window_days: number; n: number; psi: number | null; psi_status: string | null;
  score_distribution: { edges: number[]; reference: number[]; live: number[] };
  weekly_psi: { week: string; n: number; psi: number }[];
  reference_approval_rate: number; live_approval_rate: number; reference_mean_pd: number; live_mean_pd: number;
  override_rate: number; reviews: number; models_in_use: string[];
}

export default function Monitoring() {
  const [days, setDays] = useState<"30" | "90">("90");
  const { data, error, loading, reload } = useApi<Mon>("/admin/monitoring", { days });
  if (loading && !data) return <Loading rows={4} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;
  const sd = data.score_distribution;
  const bins = sd.reference.map((r, i) => ({ bin: `${Math.round(sd.edges[i])}–${Math.round(sd.edges[i + 1])}`, reference: r, live: sd.live[i] ?? 0 }));
  const tone = data.psi_status === "stable" ? "ok" : data.psi_status === "watch" ? "warn" : "flag";
  return (
    <>
      <PageHeader title="Monitoring" sub="Live score stability against the training reference, approval-rate drift and underwriter overrides. Retrain or recalibrate when PSI exceeds 0.10 or approval rates move outside tolerance."
        actions={<Seg options={[{ key: "30", label: "30 days" }, { key: "90", label: "90 days" }]} value={days} onChange={setDays} />} />
      <div className="grid g6" style={{ marginBottom: 16 }}>
        <Stat k="Population stability (PSI)" v={fixed(data.psi, 4)} s={<Badge tone={tone}>{data.psi_status ?? "no data"}</Badge>} />
        <Stat k="Live approval rate" v={pct(data.live_approval_rate)} s={`reference ${pct(data.reference_approval_rate)}`} />
        <Stat k="Live mean PD" v={pct(data.live_mean_pd, 2)} s={`reference ${pct(data.reference_mean_pd, 2)}`} />
        <Stat k="Override rate" v={pct(data.override_rate)} s={`${data.reviews} manual reviews`} />
        <Stat k="Decisions in window" v={data.n.toLocaleString("en-IN")} s={`${data.window_days} days`} />
        <Stat k="Models in use" v={data.models_in_use.length} s={<span className="mono">{data.production_model}</span>} />
      </div>
      <div className="grid g2">
        <Card title="Score distribution: training reference vs live">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={bins} margin={{ left: -12, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="bin" tick={{ fontSize: 10 }} interval={0} angle={-25} textAnchor="end" height={50} />
              <YAxis tickFormatter={(v) => `${Math.round(v * 100)}%`} />
              <Tooltip formatter={(v: number) => pct(v)} cursor={{ fill: "var(--panel-2)" }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="reference" fill="var(--c3)" name="Training (decile bins)" radius={[3, 3, 0, 0]} />
              <Bar dataKey="live" fill="var(--c1)" name="Live" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <p className="small muted">Bins are training-score deciles, so the reference is flat at 10% by construction. PSI = Σ (live − ref) · ln(live / ref).</p>
        </Card>
        <Card title="Weekly PSI">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={data.weekly_psi} margin={{ left: -6, right: 8, top: 6 }}>
              <CartesianGrid />
              <XAxis dataKey="week" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, (max: number) => Math.max(0.3, max)]} />
              <Tooltip formatter={(v: number) => v.toFixed(4)} />
              <ReferenceLine y={0.1} stroke="var(--warn)" strokeDasharray="4 3" label={{ value: "0.10 watch", fill: "var(--warn)", fontSize: 10, position: "insideTopRight" }} />
              <ReferenceLine y={0.25} stroke="var(--bad)" strokeDasharray="4 3" label={{ value: "0.25 shift", fill: "var(--bad)", fontSize: 10, position: "insideTopRight" }} />
              <Line dataKey="psi" stroke="var(--c1)" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
          <p className="small muted">Weekly samples are small (tens of applications), so weekly PSI is noisier than the window figure.</p>
        </Card>
      </div>
    </>
  );
}
