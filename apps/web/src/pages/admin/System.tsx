import { Badge, Card, ErrorBox, Loading, PageHeader } from "../../components/ui";
import { duration } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface Svc { name: string; kind: string; port?: number; status: string; version?: string; latency_ms?: number; uptime_s?: number; production_run?: string; running_jobs?: number; python?: string }
interface Sys { services: Svc[]; tables: Record<string, number> }

const ENDPOINTS: [string, string, string, string][] = [
  ["api", "POST", "/api/v1/applications", "Public intake: bureau pull → identity hashing → score → persist"],
  ["api", "GET", "/api/v1/applications/{ref}", "Public status and offer / adverse-action reasons"],
  ["api", "POST", "/api/v1/auth/login", "JWT (HS256) for staff; PBKDF2-SHA256 password hashes"],
  ["api", "GET", "/api/v1/admin/overview", "KPIs and daily series from the decisions table"],
  ["api", "GET", "/api/v1/admin/applications[/{id}]", "Queue with filters, detail with full scoring trace"],
  ["api", "POST", "/api/v1/admin/applications/{id}/review", "Underwriter decision; override tracked and audited"],
  ["api", "POST", "/api/v1/admin/simulate", "What-if scoring (not persisted)"],
  ["api", "GET", "/api/v1/admin/monitoring", "Live PSI vs training reference, drift, live fairness"],
  ["api", "POST", "/api/v1/admin/training", "Start a retraining job on the ML service"],
  ["api", "POST", "/api/v1/admin/models/{run}/promote", "Switch the production model (admin only)"],
  ["ml", "POST", "/v1/score", "Features → GraphSAGE embed → XGB+LGB → isotonic → risk engine → TreeSHAP"],
  ["ml", "GET", "/v1/models[/{run}]", "Registry and per-run report artefacts"],
  ["ml", "POST", "/v1/jobs/train", "Spawns `python -m creditai_ml.cli train` as a subprocess"],
  ["ml", "GET", "/v1/graph/neighbourhood/{id}", "Two-hop subgraph from the stored applicant graph"],
];

const TREE = `creditai/
├── apps/web/                  React 18 + TypeScript + Vite SPA (customer site + this console)
│   ├── src/{api,components,lib,pages/{public,admin}}
│   └── nginx.conf             serves the SPA, proxies /api in production
├── services/api/              FastAPI gateway · SQLAlchemy · JWT/RBAC · audit trail
│   └── app/{core,db,routers,schemas,services}
├── services/ml/               ML package + FastAPI inference service
│   ├── creditai_ml/
│   │   ├── data/              synthetic generator (Home Credit schema), splits
│   │   ├── features/          engineering, monotonic WoE / IV
│   │   ├── graph/             graph build, GraphSAGE (torch train, numpy infer), PCA fallback
│   │   ├── models/            scorecard, Optuna XGBoost + LightGBM, isotonic
│   │   ├── risk/ explain/ fairness/ evaluation/
│   │   ├── pipeline.py        8-stage orchestrator · tracking.py · registry.py
│   │   └── predictor.py       real-time scoring
│   ├── app/                   FastAPI: /v1/score, registry, jobs, graph
│   ├── configs/pipeline.toml
│   └── artifacts/runs/<run_id>/   models, metrics, curves, woe, fairness, logs
├── scripts/dev.sh             start ml + api + web together
├── docs/                      architecture, ML design, API, ADRs
├── docker-compose.yml · Makefile · .github/workflows/ci.yml`;

function Arch({ svc }: { svc: Record<string, Svc> }) {
  const box = (x: number, y: number, w: number, title: string, sub: string, s?: Svc) => (
    <g>
      <rect x={x} y={y} width={w} height={64} rx={10} fill="var(--panel)" stroke={s?.status === "ok" ? "var(--good)" : s ? "var(--bad)" : "var(--line)"} strokeWidth={1.5} />
      <circle cx={x + 14} cy={y + 18} r={4} fill={s?.status === "ok" ? "var(--good)" : s ? "var(--bad)" : "var(--c3)"} />
      <text x={x + 24} y={y + 22} fontSize={13} fontWeight={600} fill="var(--ink)">{title}</text>
      <text x={x + 12} y={y + 42} fontSize={11} fill="var(--ink-3)">{sub}</text>
      {s?.latency_ms != null && <text x={x + 12} y={y + 56} fontSize={10.5} fill="var(--ink-3)" fontFamily="var(--mono)">{s.latency_ms} ms</text>}
    </g>
  );
  const arrow = (x1: number, y1: number, x2: number, y2: number, label: string) => (
    <g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--ink-3)" strokeWidth={1.3} markerEnd="url(#ah)" />
      <text x={(x1 + x2) / 2 - (y1 === y2 ? 0 : 14)} y={(y1 + y2) / 2 - 6} fontSize={10.5} textAnchor={y1 === y2 ? "middle" : "end"} fill="var(--ink-3)">{label}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 860 250" width="100%" role="img" aria-label="Service architecture">
      <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="var(--ink-3)" /></marker></defs>
      {box(10, 90, 150, "Browser", "customer site + console")}
      {box(220, 90, 170, "web :5173", "React SPA · nginx in prod", svc.web)}
      {box(450, 90, 170, "api :8000", "FastAPI gateway · RBAC", svc.api)}
      {box(680, 20, 170, "ml :8001", "scoring · registry · jobs", svc.ml)}
      {box(680, 160, 170, `db (${svc.db?.kind ?? "sql"})`, "applications · decisions · audit", svc.db)}
      {arrow(160, 122, 218, 122, "HTTPS")}
      {arrow(390, 122, 448, 122, "/api proxy")}
      {arrow(620, 110, 678, 60, "X-Internal-Token")}
      {arrow(620, 134, 678, 190, "SQLAlchemy")}
      <text x={765} y={110} fontSize={10.5} textAnchor="middle" fill="var(--ink-3)">artifacts/runs/*</text>
    </svg>
  );
}

export default function SystemPage() {
  const { data, error, loading, reload } = useApi<Sys>("/admin/system", undefined, 10000);
  const cfg = useApi<{ path: string; toml: string }>("/admin/pipeline/config");
  if (loading && !data) return <Loading rows={4} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;
  const svc = Object.fromEntries(data.services.map((s) => [s.name, s]));
  return (
    <>
      <PageHeader title="System" sub="How CreditAI is put together: services, live health, the endpoints each one exposes, and the pipeline configuration the next training run will use." />
      <div className="stack">
        <Card title="Architecture" actions={<span className="small muted">refreshes every 10 s</span>}><Arch svc={svc} /></Card>
        <div className="grid g3">
          <Card title="Services" flush className="span2">
            <table>
              <thead><tr><th>Service</th><th>Runtime</th><th>Status</th><th className="n">Latency</th><th>Details</th></tr></thead>
              <tbody>{data.services.map((s) => (
                <tr key={s.name}>
                  <td className="mono">{s.name}{s.port ? `:${s.port}` : ""}</td>
                  <td className="small">{s.kind}</td>
                  <td><Badge tone={s.status === "ok" ? "ok" : "flag"}>{s.status}</Badge></td>
                  <td className="n mono small">{s.latency_ms != null ? `${s.latency_ms} ms` : "—"}</td>
                  <td className="small muted">
                    {s.version && `v${s.version} `}{s.uptime_s != null && `· up ${duration(s.uptime_s)} `}
                    {s.production_run && <>· serving <span className="mono">{s.production_run}</span> </>}
                    {s.running_jobs != null && `· ${s.running_jobs} job(s) running`}{s.python && ` · Python ${s.python}`}
                  </td>
                </tr>
              ))}</tbody>
            </table>
          </Card>
          <Card title="Database tables">
            <dl className="kv">{Object.entries(data.tables).map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}><dt className="mono small">{k}</dt><dd>{v.toLocaleString("en-IN")} rows</dd></div>
            ))}</dl>
          </Card>
        </div>
        <Card title="Endpoint catalogue" flush>
          <div className="tablewrap"><table>
            <thead><tr><th>Service</th><th>Method</th><th>Path</th><th>Purpose</th></tr></thead>
            <tbody>{ENDPOINTS.map(([s, m, p, d]) => (
              <tr key={s + m + p}><td><Badge tone="info">{s}</Badge></td><td className="mono small">{m}</td><td className="mono small">{p}</td><td className="small">{d}</td></tr>
            ))}</tbody>
          </table></div>
          <p className="small muted" style={{ padding: "8px 16px 14px", margin: 0 }}>Interactive OpenAPI docs: <a href="http://localhost:8000/docs" target="_blank" rel="noreferrer">api /docs</a> · <a href="http://localhost:8001/docs" target="_blank" rel="noreferrer">ml /docs</a></p>
        </Card>
        <div className="grid g2">
          <Card title="Repository layout"><pre className="code">{TREE}</pre></Card>
          <Card title={<>Pipeline config <span className="mono muted small">{cfg.data?.path}</span></>}>
            {cfg.data ? <pre className="code">{cfg.data.toml}</pre> : cfg.error ? <ErrorBox error={cfg.error} /> : <Loading rows={2} />}
          </Card>
        </div>
      </div>
    </>
  );
}
