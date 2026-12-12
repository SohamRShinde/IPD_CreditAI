import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import type { Registry, StagesFile } from "../../api/types";
import StageList from "../../components/StageList";
import { Badge, Card, ErrorBox, Loading, PageHeader, Seg } from "../../components/ui";
import { useAuth } from "../../lib/auth";
import { dateTime, duration, fixed, signed } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface Job { job_id: string; run_id: string; status: string; progress: StagesFile; error?: string | null; n_trials: number; graph_method: string }

function TrainingJob({ jobId, onDone }: { jobId: string; onDone: () => void }) {
  const { data } = useApi<Job>(`/admin/training/jobs/${jobId}`, undefined, 1500);
  const finished = !!data && data.status !== "running";
  useEffect(() => {
    if (finished) onDone();
  }, [finished, onDone]);
  if (!data?.progress?.stages) return <Loading rows={2} />;
  const done = data.progress.stages.filter((s) => s.status === "done").length;
  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="row between">
        <span className="mono small">{data.run_id}</span>
        <span className="row"><span className="small muted">{done}/8 stages</span><Badge tone={data.status}>{data.status}</Badge></span>
      </div>
      <div className="bar-track"><div className="bar-fill" style={{ width: `${(done / 8) * 100}%` }} /></div>
      {data.error && <pre className="log">{data.error}</pre>}
      <StageList stages={data.progress.stages} compact />
    </div>
  );
}

export default function Models() {
  const { data, error, loading, reload } = useApi<Registry>("/admin/models");
  const { can } = useAuth();
  const [trials, setTrials] = useState(20);
  const [method, setMethod] = useState<"graphsage" | "pca">("graphsage");
  const [job, setJob] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const train = async () => {
    setMsg(null);
    try {
      const j = await api<Job>("/admin/training", { body: { n_trials: trials, graph_method: method } });
      setJob(j.job_id);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const promote = async (runId: string) => {
    if (!confirm(`Promote ${runId} to production? New applications will be scored by it immediately.`)) return;
    try {
      await api(`/admin/models/${runId}/promote`, { method: "POST" });
      reload();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  if (loading && !data) return <Loading rows={3} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  const runs = [...(data?.runs ?? [])].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const prod = runs.find((r) => r.run_id === data?.production);

  return (
    <>
      <PageHeader title="Model registry" sub="Every training run is versioned with its config, artefacts, metrics and fairness audit. Promote a candidate to switch the model that scores live traffic." />
      <div className="grid" style={{ marginBottom: 16, gridTemplateColumns: "minmax(0, 1fr) minmax(260px, 300px)" }}>
        <Card title="Runs" flush>
          <div className="tablewrap">
            <table>
              <thead><tr><th>Run</th><th>Graph</th><th className="n">AUC</th><th className="n">KS</th><th className="n">Brier</th><th className="n">Graph lift</th><th className="n">PSI</th><th>Fairness</th><th>Status</th><th /></tr></thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.run_id} className={r.run_id === data?.production ? "hl" : ""}>
                    <td style={{ whiteSpace: "nowrap" }}><Link to={`/admin/models/${r.run_id}`} className="mono small">{r.run_id}</Link><div className="muted small">{dateTime(r.created_at)} · {duration(r.duration_s)}</div></td>
                    <td><Badge tone="info">{r.graph_method}</Badge></td>
                    <td className="n">{fixed(r.auc)}</td>
                    <td className="n">{fixed(r.ks)}</td>
                    <td className="n">{fixed(r.brier)}</td>
                    <td className="n" style={{ color: r.graph_lift > 0.005 ? "var(--good)" : undefined }}>{signed(r.graph_lift, 4)}</td>
                    <td className="n">{fixed(r.psi)}</td>
                    <td><Badge tone={r.fairness_flagged ? "flag" : "ok"}>{r.fairness_flagged ? "flag" : "pass"}</Badge></td>
                    <td><Badge>{r.status}</Badge></td>
                    <td className="n">{can("models:promote") && r.run_id !== data?.production && <button className="btn ghost sm" onClick={() => promote(r.run_id)}>Promote</button>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {prod && prod.fairness_flagged && (
            <div style={{ padding: 12 }} className="small muted">
              The production model carries a fairness flag. See <Link to="/admin/fairness">Fairness</Link> for the attribute and the recommended action.
            </div>
          )}
        </Card>
        <Card title="Train a new model">
          {can("models:train") ? (
            <div className="stack" style={{ gap: 12 }}>
              <label className="field">Optuna trials per model <b className="mono" style={{ color: "var(--ink)" }}>{trials}</b>
                <input type="range" min={3} max={60} value={trials} onChange={(e) => setTrials(+e.target.value)} />
              </label>
              <div className="field">Graph stage
                <Seg options={[{ key: "graphsage", label: "GraphSAGE" }, { key: "pca", label: "PCA fallback" }]} value={method} onChange={setMethod} />
                <span className="hint">PCA reproduces the paper's reported run (no relational signal).</span>
              </div>
              <button className="btn" onClick={train} disabled={!!job}>Start training run</button>
              {msg && <div className="error">{msg}</div>}
              <p className="small muted">Runs as a separate process on the ML service; new runs register as candidates and never replace production automatically.</p>
            </div>
          ) : <p className="muted">Your role can view models but not train them.</p>}
        </Card>
      </div>
      {job && <Card title="Training in progress" actions={<button className="btn ghost sm" onClick={() => setJob(null)}>Hide</button>}><TrainingJob jobId={job} onDone={reload} /></Card>}
      {data?.history && data.history.length > 0 && (
        <Card title="Promotion history" className="" flush>
          <table><thead><tr><th>When</th><th>Promoted</th><th>Replaced</th><th>By</th></tr></thead>
            <tbody>{[...data.history].reverse().map((h, i) => (
              <tr key={i}><td className="small">{dateTime(h.at)}</td><td className="mono small">{h.run_id}</td><td className="mono small muted">{h.previous ?? "—"}</td><td className="small">{h.by}</td></tr>
            ))}</tbody></table>
        </Card>
      )}
    </>
  );
}
