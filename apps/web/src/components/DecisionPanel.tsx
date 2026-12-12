import type { ScoreResult } from "../api/types";
import { inr, inrShort, pct } from "../lib/format";
import { NeighbourhoodGraph, ShapWaterfall, starFromSummary } from "./charts";
import { Badge, Card, Grade, Stat } from "./ui";

const VERDICT: Record<string, { label: string; tone: string; why: string }> = {
  APPROVE: { label: "Approve", tone: "good", why: "Calibrated PD is below the auto-approve cut-off and all policy rules pass." },
  REFER: { label: "Refer to underwriter", tone: "warn", why: "PD sits between the approve and decline cut-offs; manual review required." },
  DECLINE: { label: "Decline", tone: "bad", why: "A hard policy rule failed or PD is above the decline cut-off. Reason codes populate the adverse-action notice." },
};

export function DecisionHeader({ r, label }: { r: ScoreResult; label?: string }) {
  const v = VERDICT[r.decision];
  return (
    <div className={`banner ${v.tone}`} style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", padding: "14px 16px" }}>
      <Grade g={r.grade} />
      <div>
        <div style={{ fontSize: 20, fontWeight: 700, color: `var(--${v.tone})` }}>{v.label}</div>
        <div className="mono small muted">{label ? `${label} · ` : ""}score {r.score} · {r.model_version}</div>
      </div>
      <div style={{ flex: 1, minWidth: 220, color: "var(--ink-2)", fontSize: 13 }}>{v.why}</div>
    </div>
  );
}

export function DecisionStats({ r, term }: { r: ScoreResult; term: number }) {
  return (
    <div className="grid g4">
      <Stat tile k="Calibrated PD" v={pct(r.pd, 2)} s={`raw ensemble ${pct(r.pd_raw, 2)}`} />
      <Stat tile k="Expected loss" v={inrShort(r.expected_loss)} s={`${pct(r.expected_loss / r.ead, 2)} of EAD`} />
      <Stat tile k="Risk-based rate" v={pct(r.interest_rate, 2)} s="p.a., break-even + margin" />
      <Stat tile k="Monthly EMI" v={inr(r.emi)} s={`${term} months`} />
    </div>
  );
}

export default function DecisionPanel({ r, term, label }: { r: ScoreResult; term: number; label?: string }) {
  const star = starFromSummary(label ?? "applicant", r.graph.neighbours);
  const adverse = r.explanation.reasons.filter((x) => x.adverse);
  const favourable = r.explanation.reasons.filter((x) => !x.adverse);
  return (
    <div className="stack dp">
      <DecisionHeader r={r} label={label} />
      <DecisionStats r={r} term={term} />
      <div className="grid g2">
        <Card title="Why: TreeSHAP contributions (log-odds)" actions={<span className="muted small">hover a bar for feature detail</span>}>
          <ShapWaterfall base={r.explanation.base_value} contributions={r.explanation.contributions} pd={r.pd_raw} />
          <p className="muted small" style={{ marginTop: 6 }}>
            Exact TreeSHAP from XGBoost and LightGBM, averaged. Related columns (16 embedding dimensions, one-hot levels) are
            summed into one driver. Isotonic calibration then maps the raw {pct(r.pd_raw, 2)} to {pct(r.pd, 2)}.
          </p>
        </Card>
        <Card title="Reason codes">
          {adverse.length === 0 && <p className="muted">No material adverse factors.</p>}
          <ul style={{ listStyle: "none", padding: 0, margin: 0 }}>
            {[...adverse, ...favourable].map((x) => (
              <li key={x.code + x.text} className="row" style={{ padding: "7px 0", borderTop: "1px solid var(--line)", flexWrap: "nowrap", alignItems: "flex-start" }}>
                <span className={`badge ${x.adverse ? "bad" : "good"} mono`}>{x.adverse ? x.code : "+"}</span>
                <span style={{ flex: 1 }}>{x.text}</span>
                <span className="mono small muted">{x.impact > 0 ? "+" : ""}{x.impact.toFixed(2)}</span>
              </li>
            ))}
          </ul>
          <h3 style={{ marginTop: 16 }}>Policy rules</h3>
          <table>
            <tbody>
              {r.policy_rules.map((p) => (
                <tr key={p.rule}>
                  <td className="mono small">{p.rule}</td>
                  <td>{p.description}</td>
                  <td className="n"><Badge tone={p.passed ? "good" : p.effect === "approve" ? "" : "bad"}>{p.passed ? "pass" : "fail"}</Badge></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
      <div className="grid g2">
        <Card title="Applicant graph" actions={<Badge tone={r.graph.used_in_score ? "info" : "warn"}>{r.graph.used_in_score ? "GraphSAGE · used in score" : "PCA fallback · not used"}</Badge>}>
          <NeighbourhoodGraph nodes={star.nodes} edges={star.edges} height={260} dim={!r.graph.used_in_score} />
          <p className="small muted" style={{ marginTop: 8 }}>
            {r.graph.neighbour_count} linked applicant(s): {r.graph.defaulted_neighbours} defaulted, {r.graph.repaid_neighbours} repaid
            {" · "}via {Object.entries(r.graph.by_type).filter(([, v]) => v).map(([k, v]) => `${k} ×${v}`).join(", ") || "none"}
          </p>
        </Card>
        <Card title="Risk engine & challenger">
          <dl className="kv">
            <dt>PD × LGD × EAD</dt><dd className="mono">{r.pd.toFixed(4)} × {r.lgd} × {inr(r.ead)} = <b>{inr(r.expected_loss)}</b></dd>
            <dt>Rate build-up</dt>
            <dd className="mono small">
              {Object.entries(r.rate_breakdown).map(([k, v]) => `${k.replace(/_/g, " ")} ${pct(v, 2)}`).join(" + ")} = {pct(r.interest_rate, 2)}
            </dd>
            <dt>XGBoost / LightGBM</dt><dd className="mono">{pct(r.components.xgb, 2)} / {pct(r.components.lgb, 2)} (raw)</dd>
            <dt>WoE scorecard</dt><dd className="mono">PD {pct(r.scorecard.pd, 2)} · {r.scorecard.score} points</dd>
            <dt>Latency</dt><dd className="mono">{r.latency_ms} ms in the ML service</dd>
          </dl>
          <h3 style={{ marginTop: 14 }}>Scorecard: largest points lost vs best bin</h3>
          <table>
            <thead><tr><th>Variable</th><th>Bin</th><th className="n">Points</th><th className="n">Lost</th></tr></thead>
            <tbody>
              {r.scorecard.points.slice(0, 5).map((p) => (
                <tr key={p.feature}><td className="mono small">{p.feature}</td><td className="small">{p.bin}</td>
                  <td className="n">{p.points.toFixed(1)}</td><td className="n">{p.points_lost.toFixed(1)}</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  );
}
