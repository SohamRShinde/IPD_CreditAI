import { useState } from "react";
import { Link } from "react-router-dom";
import { Card, ErrorBox, Loading, PageHeader } from "../../components/ui";
import { dateTime } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface Entry { id: number; at: string; actor: string; action: string; entity: string; details: Record<string, unknown> }

const FILTERS = ["", "application", "auth", "model"];

export default function Audit() {
  const [action, setAction] = useState("");
  const [page, setPage] = useState(1);
  const { data, error, loading, reload } = useApi<{ total: number; items: Entry[] }>("/admin/audit", { action, page, size: 50 });
  const pages = data ? Math.max(1, Math.ceil(data.total / 50)) : 1;
  return (
    <>
      <PageHeader title="Audit log" sub="Append-only record of every scoring, review, login and model change: who did what, when, and with which model version." />
      <Card flush>
        <div className="row" style={{ padding: 12, borderBottom: "1px solid var(--line)" }}>
          <div className="seg">{FILTERS.map((f) => <button key={f} className={f === action ? "on" : ""} onClick={() => { setAction(f); setPage(1); }}>{f || "all"}</button>)}</div>
        </div>
        {error && <div style={{ padding: 12 }}><ErrorBox error={error} onRetry={reload} /></div>}
        {loading && !data ? <div style={{ padding: 16 }}><Loading /></div> : (
          <div className="tablewrap">
            <table>
              <thead><tr><th>When</th><th>Actor</th><th>Action</th><th>Entity</th><th>Details</th></tr></thead>
              <tbody>{data?.items.map((e) => (
                <tr key={e.id}>
                  <td className="small">{dateTime(e.at)}</td>
                  <td className="small">{e.actor}</td>
                  <td><span className="badge mono">{e.action}</span></td>
                  <td className="mono small">{e.entity.startsWith("run-") ? <Link to={`/admin/models/${e.entity}`}>{e.entity}</Link> : e.entity}</td>
                  <td className="mono small muted" style={{ maxWidth: 420, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{JSON.stringify(e.details)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
        <div className="row between" style={{ padding: 12 }}>
          <span className="small muted">{data?.total.toLocaleString("en-IN")} events</span>
          <div className="row">
            <button className="btn ghost sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
            <span className="small muted">Page {page} of {pages}</span>
            <button className="btn ghost sm" disabled={page >= pages} onClick={() => setPage(page + 1)}>Next</button>
          </div>
        </div>
      </Card>
    </>
  );
}
