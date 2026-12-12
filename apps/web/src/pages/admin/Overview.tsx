import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { AppRow, RegistryRun } from "../../api/types";
import { Badge, Card, ErrorBox, Grade, Loading, PageHeader, Seg, Stat } from "../../components/ui";
import { dateTime, fixed, inrShort, pct, relative } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface OverviewData {
  window_days: number; applications: number; approval_rate: number; refer_rate: number; decline_rate: number;
  mean_pd: number; expected_loss: number; exposure: number; latency_p50_ms: number; latency_p95_ms: number;
  grades: { grade: string; count: number }[];
  daily: { date: string; applications: number; APPROVE: number; REFER: number; DECLINE: number; approval_rate: number | null; mean_pd: number | null }[];
  recent: AppRow[]; production_model: RegistryRun | null; pending_reviews: number;
}

export default function Overview() {
  const [days, setDays] = useState<"7" | "30" | "90">("30");
  const { data, error, loading, reload } = useApi<OverviewData>("/admin/overview", { days });
  const nav = useNavigate();
  if (loading && !data) return <Loading rows={4} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;
  const daily = data.daily.map((d) => ({ ...d, label: d.date.slice(5) }));
  const m = data.production_model;
  return (
    <>
      <PageHeader title="Overview" sub="Decisioning activity across all channels, scored by the production model."
        actions={<Seg options={[{ key: "7", label: "7 days" }, { key: "30", label: "30 days" }, { key: "90", label: "90 days" }]} value={days} onChange={setDays} />} />
      <div className="grid g6" style={{ marginBottom: 16 }}>
        <Stat k="Applications" v={data.applications.toLocaleString("en-IN")} s={`last ${data.window_days} days`} />
        <Stat k="Auto-approval rate" v={pct(data.approval_rate)} s={`${pct(data.refer_rate)} referred · ${pct(data.decline_rate)} declined`} />
        <Stat k="Mean calibrated PD" v={pct(data.mean_pd, 2)} s="12-month horizon" />
        <Stat k="Expected loss" v={inrShort(data.expected_loss)} s={`on ${inrShort(data.exposure)} approved`} />
        <Stat k="Awaiting review" v={data.pending_reviews} s={<Link to="/admin/applications?status=REFER">open queue →</Link>} tone={data.pending_reviews > 20 ? "warn" : undefined} />
        <Stat k="Scoring latency" v={`${data.latency_p50_ms?.toFixed(0) ?? "—"} ms`} s={`p95 ${data.latency_p95_ms?.toFixed(0) ?? "—"} ms`} />
      </div>
      <div className="grid g3" style={{ marginBottom: 16 }}>
        <Card title="Daily decisions" className="span2">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={daily} margin={{ left: -18, right: 6, top: 6 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={18} />
              <YAxis tickLine={false} axisLine={false} allowDecimals={false} />
              <Tooltip cursor={{ fill: "var(--panel-2)" }} />
              <Bar dataKey="APPROVE" stackId="d" fill="var(--good)" name="Approved" />
              <Bar dataKey="REFER" stackId="d" fill="var(--warn)" name="Referred" />
              <Bar dataKey="DECLINE" stackId="d" fill="var(--bad)" name="Declined" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div className="legend"><span><i style={{ background: "var(--good)" }} />Approved</span><span><i style={{ background: "var(--warn)" }} />Referred</span><span><i style={{ background: "var(--bad)" }} />Declined</span></div>
        </Card>
        <Card title="Production model" actions={m && <Link to={`/admin/models/${m.run_id}`} className="small">Report →</Link>}>
          {m ? (
            <dl className="kv">
              <dt>Run</dt><dd className="mono small">{m.run_id}</dd>
              <dt>Graph stage</dt><dd><Badge tone="info">{m.graph_method}</Badge></dd>
              <dt>Test AUC</dt><dd>{fixed(m.auc)}</dd>
              <dt>KS / Gini</dt><dd>{fixed(m.ks)} / {fixed(m.gini)}</dd>
              <dt>Brier</dt><dd>{fixed(m.brier)}</dd>
              <dt>Graph lift</dt><dd>{m.graph_lift >= 0 ? "+" : ""}{fixed(m.graph_lift)} AUC</dd>
              <dt>PSI</dt><dd>{fixed(m.psi)}</dd>
              <dt>Fairness</dt><dd><Badge tone={m.fairness_flagged ? "flag" : "ok"}>{m.fairness_flagged ? "flag raised" : "pass"}</Badge></dd>
              <dt>Trained</dt><dd>{relative(m.created_at)}</dd>
            </dl>
          ) : <p className="muted">ML service unavailable.</p>}
        </Card>
      </div>
      <div className="grid g3" style={{ marginBottom: 16 }}>
        <Card title="Approval rate & mean PD">
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={daily} margin={{ left: -18, right: 6, top: 6 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={24} />
              <YAxis tickLine={false} axisLine={false} tickFormatter={(v) => `${Math.round(v * 100)}%`} domain={[0, 1]} />
              <Tooltip formatter={(v: number) => pct(v)} />
              <Line dataKey="approval_rate" stroke="var(--good)" dot={false} strokeWidth={2} connectNulls name="Approval rate" />
              <Line dataKey="mean_pd" stroke="var(--c2)" dot={false} strokeWidth={2} connectNulls name="Mean PD" />
            </LineChart>
          </ResponsiveContainer>
          <div className="legend"><span><i style={{ background: "var(--good)" }} />approval rate</span><span><i style={{ background: "var(--c2)" }} />mean PD</span></div>
        </Card>
        <Card title="Risk grade mix">
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={data.grades} margin={{ left: -18, right: 6, top: 6 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="grade" tickLine={false} axisLine={false} />
              <YAxis tickLine={false} axisLine={false} allowDecimals={false} />
              <Tooltip cursor={{ fill: "var(--panel-2)" }} />
              <Bar dataKey="count" fill="var(--c1)" radius={[3, 3, 0, 0]} name="Applications" />
            </BarChart>
          </ResponsiveContainer>
          <p className="small muted">A &lt; 2% PD · B &lt; 4% · C &lt; 8% · D &lt; 14% · E &lt; 20% · F ≥ 20%</p>
        </Card>
        <Card title="Latest applications" flush>
          <div className="tablewrap">
            <table>
              <tbody>
                {data.recent.map((a) => (
                  <tr key={a.id} className="click" onClick={() => nav(`/admin/applications/${a.id}`)}>
                    <td><div style={{ fontWeight: 500 }}>{a.applicant_name}</div><div className="muted small">{dateTime(a.created_at)}</div></td>
                    <td><Grade g={a.grade} /></td>
                    <td className="n"><Badge>{a.status}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </>
  );
}
