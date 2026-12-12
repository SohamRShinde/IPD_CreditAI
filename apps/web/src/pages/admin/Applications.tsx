import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import type { AppRow } from "../../api/types";
import { Badge, Card, ErrorBox, Grade, Loading, PageHeader, Seg } from "../../components/ui";
import { dateTime, inrShort, pct } from "../../lib/format";
import { useApi } from "../../lib/useApi";

type StatusFilter = "" | "APPROVE" | "REFER" | "DECLINE";

export default function Applications() {
  const [params, setParams] = useSearchParams();
  const status = (params.get("status") ?? "") as StatusFilter;
  const page = Number(params.get("page") ?? 1);
  const sort = params.get("sort") ?? "-created_at";
  const [q, setQ] = useState(params.get("q") ?? "");
  const nav = useNavigate();
  const size = 25;
  const { data, error, loading, reload } = useApi<{ total: number; items: AppRow[] }>("/admin/applications", {
    status, page, size, sort, q: params.get("q") ?? "", grade: params.get("grade") ?? "",
  });

  const update = (patch: Record<string, string>) => {
    const next = new URLSearchParams(params);
    Object.entries(patch).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)));
    if (!("page" in patch)) next.delete("page");
    setParams(next);
  };
  useEffect(() => {
    const t = setTimeout(() => { if ((params.get("q") ?? "") !== q) update({ q }); }, 300);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q]);

  const pages = data ? Math.max(1, Math.ceil(data.total / size)) : 1;
  const sortBy = (k: string) => update({ sort: sort === `-${k}` ? k : `-${k}` });
  const arrow = (k: string) => (sort === `-${k}` ? " ↓" : sort === k ? " ↑" : "");

  return (
    <>
      <PageHeader title="Applications" sub="Every scored application with the model's recommendation and the final decision after review." />
      <Card flush>
        <div className="row between" style={{ padding: 12, borderBottom: "1px solid var(--line)" }}>
          <Seg<StatusFilter> options={[{ key: "", label: "All" }, { key: "REFER", label: "Referred" }, { key: "APPROVE", label: "Approved" }, { key: "DECLINE", label: "Declined" }]}
            value={status} onChange={(v) => update({ status: v })} />
          <div className="row">
            <select value={params.get("grade") ?? ""} onChange={(e) => update({ grade: e.target.value })} style={{ width: 120 }}>
              <option value="">All grades</option>{"ABCDEF".split("").map((g) => <option key={g} value={g}>Grade {g}</option>)}
            </select>
            <input placeholder="Search ref, name, city" value={q} onChange={(e) => setQ(e.target.value)} style={{ width: 220 }} />
          </div>
        </div>
        {error && <div style={{ padding: 12 }}><ErrorBox error={error} onRetry={reload} /></div>}
        {loading && !data ? <div style={{ padding: 16 }}><Loading /></div> : (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  <th style={{ cursor: "pointer" }} onClick={() => sortBy("created_at")}>Submitted{arrow("created_at")}</th>
                  <th>Reference</th><th>Applicant</th>
                  <th className="n" style={{ cursor: "pointer" }} onClick={() => sortBy("amount")}>Amount{arrow("amount")}</th>
                  <th className="n" style={{ cursor: "pointer" }} onClick={() => sortBy("pd")}>PD{arrow("pd")}</th>
                  <th>Grade</th><th>Model</th><th>Final</th><th>Channel</th>
                </tr>
              </thead>
              <tbody>
                {data?.items.map((a) => (
                  <tr key={a.id} className="click" onClick={() => nav(`/admin/applications/${a.id}`)}>
                    <td className="small">{dateTime(a.created_at)}</td>
                    <td className="mono small">{a.ref}</td>
                    <td><div style={{ fontWeight: 500 }}>{a.applicant_name}</div><div className="muted small">{a.city}</div></td>
                    <td className="n">{inrShort(a.amount)}<div className="muted small">{a.term_months} mo</div></td>
                    <td className="n">{pct(a.pd, 2)}</td>
                    <td><Grade g={a.grade} /></td>
                    <td><Badge>{a.model_decision}</Badge></td>
                    <td>{a.status !== a.model_decision || a.reviewed ? <Badge>{a.status}</Badge> : <span className="muted small">—</span>}</td>
                    <td><span className="badge">{a.channel}</span></td>
                  </tr>
                ))}
                {data && data.items.length === 0 && <tr><td colSpan={9} className="empty">No applications match these filters.</td></tr>}
              </tbody>
            </table>
          </div>
        )}
        <div className="row between" style={{ padding: 12 }}>
          <span className="muted small">{data ? `${data.total.toLocaleString("en-IN")} applications` : ""}</span>
          <div className="row">
            <button className="btn ghost sm" disabled={page <= 1} onClick={() => update({ page: String(page - 1) })}>Previous</button>
            <span className="small muted">Page {page} of {pages}</span>
            <button className="btn ghost sm" disabled={page >= pages} onClick={() => update({ page: String(page + 1) })}>Next</button>
          </div>
        </div>
      </Card>
    </>
  );
}
