import { useState } from "react";
import type { StageState } from "../api/types";
import { duration } from "../lib/format";
import { Badge } from "./ui";

const MODULES: Record<string, string> = {
  data: "creditai_ml/data/{synthetic,loader}.py",
  features: "creditai_ml/features/{engineering,woe}.py",
  graph: "creditai_ml/graph/{build,sage,fallback}.py",
  training: "creditai_ml/models/{scorecard,boosting}.py",
  calibration: "creditai_ml/models/calibration.py · evaluation/metrics.py",
  risk: "creditai_ml/risk/engine.py",
  explain: "creditai_ml/explain/reasons.py",
  fairness: "creditai_ml/fairness/audit.py",
};

export default function StageList({ stages, compact }: { stages: StageState[]; compact?: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const total = stages.reduce((s, x) => s + (x.duration_s ?? 0), 0) || 1;
  return (
    <div className="stack" style={{ gap: 8 }}>
      {stages.map((s, i) => (
        <div key={s.key} className="card" style={{ padding: 12, borderColor: s.status === "running" ? "var(--accent)" : undefined }}>
          <div className="row between" style={{ cursor: "pointer" }} onClick={() => setOpen(open === s.key ? null : s.key)}>
            <div className="row" style={{ gap: 10, flexWrap: "nowrap", minWidth: 0 }}>
              <span className="mono small muted">{String(i + 1).padStart(2, "0")}</span>
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 600 }}>{s.name}</div>
                {!compact && <div className="small muted">{s.description} · <span className="mono">{MODULES[s.key]}</span></div>}
              </div>
            </div>
            <div className="row">
              <span className="mono small muted">{duration(s.duration_s)}</span>
              <Badge tone={s.status}>{s.status}</Badge>
            </div>
          </div>
          {s.duration_s != null && (
            <div className="bar-track" style={{ marginTop: 8, height: 4 }}>
              <div className="bar-fill" style={{ width: `${(s.duration_s / total) * 100}%`, background: "var(--good)" }} />
            </div>
          )}
          {(open === s.key || s.status === "running") && s.logs.length > 0 && (
            <pre className="log" style={{ marginTop: 10, maxHeight: 220 }}>{s.logs.join("\n")}</pre>
          )}
        </div>
      ))}
    </div>
  );
}
