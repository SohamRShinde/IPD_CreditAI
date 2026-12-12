import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import type { ModelMetric, Report } from "../../api/types";
import FairnessAttr from "../../components/FairnessAttr";
import StageList from "../../components/StageList";
import { Badge, Card, ErrorBox, Loading, Meter, PageHeader, Stat, Tabs } from "../../components/ui";
import { dateTime, duration, fixed, inrShort, pct, signed } from "../../lib/format";
import { useApi } from "../../lib/useApi";

type Tab = "pipeline" | "performance" | "calibration" | "features" | "explain" | "graph" | "tuning" | "risk" | "fairness" | "config";
const TABS: { key: Tab; label: string }[] = [
  { key: "pipeline", label: "Pipeline" }, { key: "performance", label: "Performance" }, { key: "calibration", label: "Calibration" },
  { key: "features", label: "WoE & scorecard" }, { key: "explain", label: "Explainability" }, { key: "graph", label: "Graph" },
  { key: "tuning", label: "Tuning" }, { key: "risk", label: "Risk engine" }, { key: "fairness", label: "Fairness" }, { key: "config", label: "Config" },
];
const ORDER = ["scorecard", "ensemble_tabular", "ensemble_tabular_calibrated", "xgb", "lgb", "ensemble_graph_raw", "final"];
const SEGMENT_LABEL: Record<string, string> = {
  all: "All applicants", thin_file: "Thin file", linked: "Linked (≥ 1)", isolated: "No links",
  planted_ring_members: "Fraud rings †", households: "Households †",
};

export default function ModelReport() {
  const { runId = "" } = useParams();
  const { data: r, error, loading, reload } = useApi<Report>(`/admin/models/${runId}`);
  const [tab, setTab] = useState<Tab>("pipeline");
  if (loading && !r) return <Loading rows={4} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!r) return null;
  const m = r.manifest;
  return (
    <>
      <PageHeader title={`Model ${runId}`}
        sub={m ? <>Trained {dateTime(m.created_at)} in {duration(m.duration_s)} · graph stage <b>{m.graph_method}</b> · {m.n_trials} Optuna trials · {m.features.tabular} tabular + {m.features.embedding} embedding features · Python {m.python}</> : "Run in progress or failed"}
        actions={<Link to="/admin/models" className="btn ghost sm">Registry</Link>} />
      {m && (
        <div className="grid g6" style={{ marginBottom: 16 }}>
          <Stat k="Test AUC-ROC" v={fixed(m.headline.auc)} s={r.metrics && `95% CI ${fixed(r.metrics.models.final.auc_ci_low, 3)}–${fixed(r.metrics.models.final.auc_ci_high, 3)}`} />
          <Stat k="Gini" v={fixed(m.headline.gini)} s="2·AUC − 1" />
          <Stat k="KS" v={fixed(m.headline.ks)} s="max |F₁ − F₀|" />
          <Stat k="Brier" v={fixed(m.headline.brier)} s={`ECE ${fixed(m.headline.ece, 4)}`} />
          <Stat k="Graph lift (ΔAUC)" v={signed(m.graph_lift.delta_auc, 4)} s={`CI ${signed(m.graph_lift.ci_low, 3)} to ${signed(m.graph_lift.ci_high, 3)}`} tone={m.graph_lift.ci_low > 0 ? "good" : undefined} />
          <Stat k="PSI train→test" v={fixed(m.psi)} s={m.psi < 0.1 ? "no significant shift" : "investigate"} />
        </div>
      )}
      <Tabs tabs={TABS} value={tab} onChange={setTab} />
      {tab === "pipeline" && <PipelineTab r={r} />}
      {tab === "performance" && r.metrics && <PerformanceTab r={r} />}
      {tab === "calibration" && r.curves && <CalibrationTab r={r} />}
      {tab === "features" && r.woe && <FeaturesTab r={r} />}
      {tab === "explain" && r.importance && <ExplainTab r={r} />}
      {tab === "graph" && r.graph && <GraphTab r={r} />}
      {tab === "tuning" && r.tuning && <TuningTab r={r} />}
      {tab === "risk" && r.risk && <RiskTab r={r} />}
      {tab === "fairness" && r.fairness && (
        <div className="grid g2">{Object.entries(r.fairness.attributes).map(([k, a]) => <FairnessAttr key={k} name={k} a={a as never} />)}</div>
      )}
      {tab === "config" && <Card title="Run configuration (config.json, copied at train time)"><pre className="code">{JSON.stringify(r.config, null, 2)}</pre></Card>}
    </>
  );
}

/* ------------------------------------------------------------------------------------------------ */
function PipelineTab({ r }: { r: Report }) {
  const log = useApi<{ lines: string[] }>(`/admin/models/${r.run_id}/log`);
  const d = r.data;
  return (
    <div className="grid g3">
      <div className="span2">{r.stages ? <StageList stages={r.stages.stages} /> : <Loading />}</div>
      <div className="stack">
        {d && (
          <Card title="Dataset">
            <dl className="kv">
              <dt>Source</dt><dd className="small">{d.source}</dd>
              <dt>Rows</dt><dd>{d.rows.toLocaleString("en-IN")}</dd>
              <dt>Default rate</dt><dd>{pct(d.default_rate, 2)}</dd>
            </dl>
            <table style={{ marginTop: 10 }}>
              <thead><tr><th>Split</th><th className="n">Rows</th><th className="n">Bad rate</th></tr></thead>
              <tbody>{Object.entries(d.splits as Record<string, { rows: number; default_rate: number }>).map(([k, v]) => (
                <tr key={k}><td>{k}</td><td className="n">{v.rows.toLocaleString("en-IN")}</td><td className="n">{pct(v.default_rate, 2)}</td></tr>
              ))}</tbody>
            </table>
            <p className="small muted" style={{ marginTop: 8 }}>Calibration rows are held apart from the Optuna validation split.</p>
          </Card>
        )}
        <Card title="run.log"><pre className="log" style={{ maxHeight: 460 }}>{log.data?.lines.join("\n") ?? "…"}</pre></Card>
      </div>
    </div>
  );
}

function PerformanceTab({ r }: { r: Report }) {
  const models = r.metrics.models as Record<string, ModelMetric>;
  const roc = useMemo(() => {
    const c = r.curves.roc;
    return c.final.map((p: { fpr: number; tpr: number }, i: number) => ({
      fpr: p.fpr, final: p.tpr, tabular: c.ensemble_tabular[i]?.tpr, scorecard: c.scorecard[i]?.tpr, random: p.fpr,
    }));
  }, [r]);
  const sd = r.curves.score_distribution;
  const dist = sd.good.map((g: number, i: number) => ({ score: Math.round((sd.edges[i] + sd.edges[i + 1]) / 2), good: g, bad: sd.bad[i] }));
  const gl = r.metrics.graph_lift;
  return (
    <div className="stack">
      <Card title="Held-out test set" flush>
        <div className="tablewrap"><table>
          <thead><tr><th>Model</th><th className="n">AUC-ROC</th><th className="n">95% CI</th><th className="n">Gini</th><th className="n">KS</th><th className="n">Avg precision</th><th className="n">Brier</th><th className="n">ECE</th></tr></thead>
          <tbody>{ORDER.filter((k) => models[k]).map((k) => {
            const x = models[k];
            return (
              <tr key={k} className={k === "final" ? "hl" : ""}>
                <td>{k === "final" ? <b>{x.label}</b> : x.label}</td>
                <td className="n">{fixed(x.auc)}</td><td className="n muted small">{fixed(x.auc_ci_low, 3)}–{fixed(x.auc_ci_high, 3)}</td>
                <td className="n">{fixed(x.gini)}</td><td className="n">{fixed(x.ks)}</td><td className="n">{fixed(x.average_precision)}</td>
                <td className="n">{fixed(x.brier)}</td><td className="n">{fixed(x.ece)}</td>
              </tr>
            );
          })}</tbody>
        </table></div>
        <p className="small muted" style={{ padding: "8px 16px 14px", margin: 0 }}>
          Graph ablation: the tabular-only and graph-augmented ensembles use identical hyper-parameters, so ΔAUC = {signed(gl.delta_auc, 4)} (paired bootstrap 95% CI {signed(gl.ci_low, 4)} to {signed(gl.ci_high, 4)}, one-sided p ≈ {gl.p_value_one_sided}) isolates the contribution of relational features.
          Scorecard → final: ΔAUC {signed(r.metrics.scorecard_vs_final.delta_auc, 4)}.
        </p>
      </Card>
      <div className="grid g2">
        <Card title="ROC curve">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={roc} margin={{ left: -12, right: 8, top: 6 }}>
              <CartesianGrid />
              <XAxis dataKey="fpr" type="number" domain={[0, 1]} tickCount={6} label={{ value: "False positive rate", position: "insideBottom", offset: -2, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} tickCount={6} />
              <Tooltip formatter={(v: number) => v.toFixed(3)} labelFormatter={(v) => `FPR ${Number(v).toFixed(2)}`} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line dataKey="random" stroke="var(--c3)" strokeDasharray="4 4" dot={false} name="Random" />
              <Line dataKey="scorecard" stroke="var(--c2)" dot={false} strokeWidth={2} name={`Scorecard ${fixed(models.scorecard.auc, 3)}`} />
              <Line dataKey="tabular" stroke="var(--c4)" dot={false} strokeWidth={2} name={`Tabular ensemble ${fixed(models.ensemble_tabular.auc, 3)}`} />
              <Line dataKey="final" stroke="var(--c1)" dot={false} strokeWidth={2.4} name={`Final ${fixed(models.final.auc, 3)}`} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="KS separation (final model)">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={r.curves.ks} margin={{ left: -12, right: 8, top: 6 }}>
              <CartesianGrid />
              <XAxis dataKey="q" type="number" domain={[0, 1]} tickCount={6} label={{ value: "Share of applicants, riskiest first", position: "insideBottom", offset: -2, fontSize: 11 }} />
              <YAxis domain={[0, 1]} tickCount={6} />
              <Tooltip formatter={(v: number) => pct(v)} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line dataKey="bad" stroke="var(--bad)" dot={false} strokeWidth={2} name="Defaulters F₁" />
              <Line dataKey="good" stroke="var(--good)" dot={false} strokeWidth={2} name="Repayers F₀" />
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>
      <div className="grid g3">
        <Card title="Score distribution by outcome">
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart data={dist} margin={{ left: -12, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="score" />
              <YAxis tickFormatter={(v) => `${Math.round(v * 100)}%`} />
              <Tooltip formatter={(v: number) => pct(v)} />
              <Area dataKey="good" stroke="var(--good)" fill="var(--good)" fillOpacity={0.25} name="Repayers" />
              <Area dataKey="bad" stroke="var(--bad)" fill="var(--bad)" fillOpacity={0.25} name="Defaulters" />
            </AreaChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Segment analysis: where the graph helps" className="span2" flush>
          <div className="tablewrap"><table>
            <thead><tr><th>Segment</th><th className="n">n</th><th className="n">Default rate</th><th className="n">Mean PD tab → final</th><th className="n">AUC tab → final</th><th className="n">Defaulters approved</th></tr></thead>
            <tbody>{r.metrics.segments.map((s: Record<string, number | string>) => (
              <tr key={s.segment as string}>
                <td>{SEGMENT_LABEL[s.segment as string] ?? s.segment}</td>
                <td className="n">{Number(s.n).toLocaleString("en-IN")}</td>
                <td className="n">{pct(s.observed_default_rate as number)}</td>
                <td className="n">{pct(s.mean_pd_tabular as number)} → <b>{pct(s.mean_pd_final as number)}</b></td>
                <td className="n">{s.auc_tabular != null ? <>{fixed(s.auc_tabular as number, 3)} → <b>{fixed(s.auc_final as number, 3)}</b></> : "—"}</td>
                <td className="n">{s.bads_approved_tabular != null ? <>{pct(s.bads_approved_tabular as number)} → <b>{pct(s.bads_approved_final as number)}</b></> : "—"}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </Card>
      </div>
    </div>
  );
}

function CalibrationTab({ r }: { r: Report }) {
  const rel = r.curves.reliability.raw.map((p: { predicted: number; observed: number }, i: number) => ({
    raw_pred: p.predicted, raw_obs: p.observed, cal_pred: r.curves.reliability.calibrated[i]?.predicted, cal_obs: r.curves.reliability.calibrated[i]?.observed,
  }));
  const raw = models(r).ensemble_graph_raw, fin = models(r).final;
  return (
    <div className="grid g2">
      <Card title="Reliability diagram (deciles, test set)">
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ left: -12, right: 8, top: 6 }}>
            <CartesianGrid />
            <XAxis type="number" dataKey="x" name="Predicted" domain={[0, "auto"]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
            <YAxis type="number" dataKey="y" name="Observed" domain={[0, "auto"]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
            <ZAxis range={[50, 50]} />
            <Tooltip formatter={(v: number) => pct(v, 2)} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Scatter name="Raw ensemble" data={rel.map((p: { raw_pred: number; raw_obs: number }) => ({ x: p.raw_pred, y: p.raw_obs }))} fill="var(--c2)" line />
            <Scatter name="After isotonic" data={rel.map((p: { cal_pred: number; cal_obs: number }) => ({ x: p.cal_pred, y: p.cal_obs }))} fill="var(--c1)" line />
            <Scatter name="Perfect" data={[{ x: 0, y: 0 }, { x: 0.45, y: 0.45 }]} fill="var(--c3)" line={{ strokeDasharray: "4 4" }} shape={() => <g />} />
          </ScatterChart>
        </ResponsiveContainer>
      </Card>
      <Card title="Isotonic mapping (raw → calibrated PD)">
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={r.curves.calibration_mapping} margin={{ left: -12, right: 8, top: 6 }}>
            <CartesianGrid />
            <XAxis dataKey="raw" type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
            <YAxis tickFormatter={(v) => `${Math.round(v * 100)}%`} />
            <Tooltip formatter={(v: number) => pct(v, 2)} labelFormatter={(v) => `raw ${pct(Number(v), 1)}`} />
            <Line dataKey="calibrated" stroke="var(--c1)" dot={false} strokeWidth={2} type="stepAfter" />
          </LineChart>
        </ResponsiveContainer>
        <p className="small muted">Fitted on {r.data?.splits?.calib?.rows?.toLocaleString("en-IN")} calibration rows that neither the trees nor Optuna saw. The step function creates ties, which is why calibration costs a little AUC.</p>
      </Card>
      <Card title="Calibration metrics" className="span2">
        <table>
          <thead><tr><th /><th className="n">Brier</th><th className="n">Log loss</th><th className="n">ECE</th><th className="n">Mean PD</th><th className="n">Observed</th><th className="n">AUC</th></tr></thead>
          <tbody>
            {[raw, fin].map((x) => (
              <tr key={x.label}><td>{x.label}</td><td className="n">{fixed(x.brier, 5)}</td><td className="n">{fixed(x.log_loss, 4)}</td><td className="n">{fixed(x.ece, 4)}</td>
                <td className="n">{pct(x.mean_pd, 2)}</td><td className="n">{pct(x.observed_rate, 2)}</td><td className="n">{fixed(x.auc)}</td></tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
const models = (r: Report) => r.metrics.models as Record<string, ModelMetric>;

function FeaturesTab({ r }: { r: Report }) {
  const iv = r.woe.iv as { feature: string; iv: number; bins: number; kind: string }[];
  const [sel, setSel] = useState(iv[0]?.feature);
  const f = r.woe.features[sel];
  const sc = r.scorecard;
  const strength = (v: number) => (v >= 0.5 ? "very strong" : v >= 0.3 ? "strong" : v >= 0.1 ? "medium" : v >= 0.02 ? "weak" : "unpredictive");
  return (
    <div className="grid g3">
      <Card title="Information Value" flush>
        <div className="tablewrap"><table>
          <thead><tr><th>Variable</th><th className="n">IV</th><th /></tr></thead>
          <tbody>{iv.map((x) => (
            <tr key={x.feature} className={`click ${x.feature === sel ? "hl" : ""}`} onClick={() => setSel(x.feature)}>
              <td className="mono small">{x.feature}{!r.woe.selected.includes(x.feature) && <span className="muted"> · dropped</span>}</td>
              <td className="n">{x.iv.toFixed(3)}</td>
              <td style={{ width: 90 }}><Meter value={x.iv} max={iv[0].iv} color={x.iv < 0.02 ? "var(--c3)" : undefined} /></td>
            </tr>
          ))}</tbody>
        </table></div>
      </Card>
      <div className="span2 stack">
        {f && (
          <Card title={<>WoE bins: <span className="mono">{sel}</span></>} actions={<Badge tone="info">IV {f.iv.toFixed(3)} · {strength(f.iv)}</Badge>}>
            <ResponsiveContainer width="100%" height={220}>
              <ComposedChart data={f.bins} margin={{ left: -8, right: 8, top: 6 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={0} angle={-20} textAnchor="end" height={54} />
                <YAxis yAxisId="l" tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                <YAxis yAxisId="r" orientation="right" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar yAxisId="l" dataKey="event_rate" fill="var(--c2)" name="Default rate" radius={[3, 3, 0, 0]} />
                <Line yAxisId="r" dataKey="woe" stroke="var(--c1)" strokeWidth={2} name="WoE" />
              </ComposedChart>
            </ResponsiveContainer>
            <table>
              <thead><tr><th>Bin</th><th className="n">Share</th><th className="n">Defaults</th><th className="n">Rate</th><th className="n">WoE</th><th className="n">IV</th></tr></thead>
              <tbody>{f.bins.map((b: Record<string, number | string>) => (
                <tr key={b.label as string}><td className="mono small">{b.label}</td><td className="n">{pct(b.share as number)}</td><td className="n">{b.events}</td>
                  <td className="n">{pct(b.event_rate as number, 2)}</td><td className="n">{(b.woe as number).toFixed(3)}</td><td className="n">{(b.iv as number).toFixed(4)}</td></tr>
              ))}</tbody>
            </table>
          </Card>
        )}
        <Card title="Scorecard points" actions={<span className="small muted mono">PDO {sc.pdo} · {sc.base_score} pts at {sc.base_odds}:1 · factor {sc.factor.toFixed(2)} · offset {sc.offset.toFixed(1)}</span>} flush>
          <div className="tablewrap" style={{ maxHeight: 420 }}><table>
            <thead><tr><th>Variable</th><th>Bin</th><th className="n">WoE</th><th className="n">β</th><th className="n">Points</th></tr></thead>
            <tbody>{(sc.table as Record<string, number | string>[]).filter((t) => t.feature === sel || !r.woe.selected.includes(sel)).map((t, i) => (
              <tr key={i}><td className="mono small">{t.feature}</td><td className="small">{t.bin}</td><td className="n">{(t.woe as number).toFixed(3)}</td>
                <td className="n">{(t.coefficient as number).toFixed(3)}</td><td className="n"><b>{(t.points as number).toFixed(1)}</b></td></tr>
            ))}</tbody>
          </table></div>
        </Card>
      </div>
    </div>
  );
}

function ExplainTab({ r }: { r: Report }) {
  const imp = r.importance;
  return (
    <div className="grid g2">
      <Card title="Global importance by driver (mean |SHAP|, log-odds)">
        <ResponsiveContainer width="100%" height={360}>
          <BarChart data={imp.by_group} layout="vertical" margin={{ left: 10, right: 24 }}>
            <CartesianGrid horizontal={false} />
            <XAxis type="number" />
            <YAxis type="category" dataKey="label" width={170} tick={{ fontSize: 11 }} />
            <Tooltip formatter={(v: number) => v.toFixed(4)} />
            <Bar dataKey="mean_abs_shap" fill="var(--c1)" radius={[0, 3, 3, 0]} name="mean |SHAP|" />
          </BarChart>
        </ResponsiveContainer>
        <p className="small muted">TreeSHAP additivity check on 3,000 rows: max |φ₀ + Σφⱼ − f(x)| = {imp.additivity_max_error.toExponential(2)}.</p>
      </Card>
      <div className="stack">
        <Card title="Most common top reason among declines">
          {imp.top_reason_among_declines.map((x: { code: string; label: string; share: number }) => (
            <div key={x.code} style={{ marginBottom: 10 }}>
              <div className="row between small"><span><span className="badge bad mono">{x.code}</span> {x.label}</span><b>{pct(x.share)}</b></div>
              <Meter value={x.share} color="var(--bad)" />
            </div>
          ))}
        </Card>
        <Card title="Top individual columns" flush>
          <div className="tablewrap" style={{ maxHeight: 340 }}><table>
            <tbody>{imp.by_feature.map((x: { feature: string; label: string; mean_abs_shap: number }) => (
              <tr key={x.feature}><td className="mono small">{x.feature}</td><td className="small muted">{x.label}</td><td className="n">{x.mean_abs_shap.toFixed(4)}</td></tr>
            ))}</tbody>
          </table></div>
        </Card>
      </div>
    </div>
  );
}

function GraphTab({ r }: { r: Report }) {
  const g = r.graph, s = g.stats;
  const edges = Object.entries(s.edges_by_type as Record<string, number>).map(([type, count]) => ({ type, count }));
  return (
    <div className="stack">
      <div className="grid g6">
        <Stat k="Nodes" v={s.nodes.toLocaleString("en-IN")} s={`${pct(s.connected_share)} linked`} />
        <Stat k="Edges" v={s.edges.toLocaleString("en-IN")} s={`mean degree ${s.mean_degree}`} />
        <Stat k="Connected groups" v={s.components.toLocaleString("en-IN")} s={`largest ${s.largest_component}`} />
        <Stat k="Max degree" v={s.max_degree} s={`hub cap ${g.config.max_group_size}`} />
        <Stat k="Planted rings" v={s.planted_rings ?? "—"} s={`${s.planted_ring_members ?? 0} members (synthetic)`} />
        <Stat k={g.method === "graphsage" ? "GNN best val AUC" : "PCA variance"} v={g.method === "graphsage" ? fixed(g.best_val_auc) : pct(g.explained_variance)} s={g.method === "graphsage" ? `epoch ${g.best_epoch} · neighbourhood only` : "no relational signal"} />
      </div>
      <div className="grid g3">
        <Card title="Edges by type">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={edges} margin={{ left: -12, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} /><XAxis dataKey="type" /><YAxis /><Tooltip cursor={{ fill: "var(--panel-2)" }} />
              <Bar dataKey="count" fill="var(--c4)" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Degree distribution">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={s.degree_histogram} margin={{ left: -4, right: 8, top: 6 }}>
              <CartesianGrid vertical={false} /><XAxis dataKey="bucket" /><YAxis scale="log" domain={[1, "auto"]} allowDataOverflow /><Tooltip cursor={{ fill: "var(--panel-2)" }} />
              <Bar dataKey="count" fill="var(--c5)" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <p className="small muted">Log scale. Most applicants are isolated; the graph matters for the minority who share identifiers.</p>
        </Card>
        <Card title="GraphSAGE training">
          {g.training?.length ? (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={g.training} margin={{ left: -12, right: 8, top: 6 }}>
                <CartesianGrid /><XAxis dataKey="epoch" /><YAxis yAxisId="a" domain={["auto", "auto"]} /><YAxis yAxisId="l" orientation="right" domain={["auto", "auto"]} />
                <Tooltip /><Legend wrapperStyle={{ fontSize: 12 }} />
                <Line yAxisId="a" dataKey="val_auc" stroke="var(--c1)" dot={false} name="val AUC" />
                <Line yAxisId="l" dataKey="loss" stroke="var(--c2)" dot={false} name="train loss" />
              </LineChart>
            </ResponsiveContainer>
          ) : <p className="muted">PCA fallback run: no GNN training.</p>}
        </Card>
      </div>
      <Card title="Leakage controls in the graph stage">
        <ul style={{ margin: 0, paddingLeft: 18 }} className="small">
          <li>Only training-split outcomes are ever visible to the GNN as neighbour labels; test applicants are embedded exactly like new applicants.</li>
          <li>Label trick: {pct(g.config.label_mask_rate, 0)} of training labels are hidden each epoch and the loss is computed only on those nodes.</li>
          <li>Training-row embeddings are produced out-of-fold ({g.config.oof_folds} folds), so the ensemble never trains on leaked embeddings.</li>
          <li>The self path sees only link counts (dim {g.self_dim ?? "—"}); messages carry neighbour features + known outcome (dim {g.message_dim ?? "—"}). The embedding is purely relational.</li>
        </ul>
      </Card>
    </div>
  );
}

function TuningTab({ r }: { r: Report }) {
  return (
    <div className="grid g2">
      {(["xgb", "lgb"] as const).map((k) => {
        const t = r.tuning[k];
        let best = 0;
        const pts = t.trials.map((x: { trial: number; auc: number }) => { best = Math.max(best, x.auc); return { trial: x.trial + 1, auc: x.auc, best }; });
        return (
          <Card key={k} title={k === "xgb" ? "XGBoost: Optuna TPE search" : "LightGBM: Optuna TPE search"}>
            <ResponsiveContainer width="100%" height={240}>
              <ComposedChart data={pts} margin={{ left: -4, right: 8, top: 6 }}>
                <CartesianGrid /><XAxis dataKey="trial" /><YAxis domain={["auto", "auto"]} tickFormatter={(v) => v.toFixed(3)} />
                <Tooltip formatter={(v: number) => v.toFixed(4)} />
                <Scatter dataKey="auc" fill="var(--c3)" name="trial AUC" />
                <Line dataKey="best" stroke="var(--c1)" dot={false} strokeWidth={2} type="stepAfter" name="best so far" />
              </ComposedChart>
            </ResponsiveContainer>
            <h3 style={{ marginTop: 10 }}>Best parameters</h3>
            <dl className="kv">{Object.entries(t.best_params as Record<string, number>).map(([p, v]) => (
              <div key={p} style={{ display: "contents" }}><dt className="mono small">{p}</dt><dd className="mono small">{typeof v === "number" ? +v.toPrecision(4) : v}</dd></div>
            ))}</dl>
          </Card>
        );
      })}
    </div>
  );
}

function RiskTab({ r }: { r: Report }) {
  const k = r.risk;
  return (
    <div className="grid g2">
      <Card title="Grade table (test set)" flush>
        <table>
          <thead><tr><th>Grade</th><th className="n">Share</th><th className="n">Mean PD</th><th className="n">Observed</th><th className="n">Mean rate</th></tr></thead>
          <tbody>{k.grades.map((g: Record<string, number | string>) => (
            <tr key={g.grade as string}><td><span className={`grade ${g.grade}`}>{g.grade}</span></td><td className="n">{pct(g.share as number)}</td>
              <td className="n">{pct(g.mean_pd as number, 2)}</td><td className="n">{pct(g.observed_default_rate as number, 2)}</td><td className="n">{pct(g.mean_rate as number, 2)}</td></tr>
          ))}</tbody>
        </table>
        <p className="small muted" style={{ padding: "8px 16px 14px", margin: 0 }}>Mean PD tracking the observed default rate grade by grade is what calibration buys: EL = PD × LGD × EAD can be booked directly.</p>
      </Card>
      <Card title="Policy outcome (test set)" flush>
        <table>
          <thead><tr><th>Decision</th><th className="n">Share</th><th className="n">Observed default</th><th className="n">Exposure</th><th className="n">Expected loss</th></tr></thead>
          <tbody>{k.decisions.map((d: Record<string, number | string>) => (
            <tr key={d.decision as string}><td><Badge>{d.decision}</Badge></td><td className="n">{pct(d.share as number)}</td>
              <td className="n">{pct(d.observed_default_rate as number, 2)}</td><td className="n">{inrShort(d.exposure as number)}</td><td className="n">{inrShort(d.expected_loss as number)}</td></tr>
          ))}</tbody>
        </table>
      </Card>
      <Card title="Decision policy"><pre className="code">{JSON.stringify(k.policy, null, 2)}</pre></Card>
      <Card title="Pricing: rate = CoF + opex + margin + PD·LGD/(1−PD)"><pre className="code">{JSON.stringify(k.pricing, null, 2)}</pre></Card>
    </div>
  );
}
