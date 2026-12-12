import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../../api/client";
import type { AppDetail, DecisionCode } from "../../api/types";
import DecisionPanel from "../../components/DecisionPanel";
import { Badge, Card, ErrorBox, Loading, PageHeader, Tabs } from "../../components/ui";
import { useAuth } from "../../lib/auth";
import { dateTime, inr, pct } from "../../lib/format";
import { useApi } from "../../lib/useApi";

type Tab = "decision" | "application" | "payload" | "history";

export default function ApplicationDetail() {
  const { id } = useParams();
  const { data, error, loading, reload, setData } = useApi<AppDetail>(`/admin/applications/${id}`);
  const { can } = useAuth();
  const [tab, setTab] = useState<Tab>("decision");
  const [action, setAction] = useState<DecisionCode>("APPROVE");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  if (loading && !data) return <Loading rows={4} />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;
  const r = data.decision;

  const review = async () => {
    setBusy(true);
    setMsg(null);
    try {
      setData(await api<AppDetail>(`/admin/applications/${data.id}/review`, { body: { action, note } }));
      setNote("");
      setMsg("Decision recorded and added to the audit trail.");
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        title={data.applicant_name}
        sub={<><span className="mono">{data.ref}</span> · submitted {dateTime(data.created_at)} · {data.city} · {data.channel} channel</>}
        actions={<><Badge>{data.status}</Badge><Link to="/admin/applications" className="btn ghost sm">Back to queue</Link></>}
      />
      {data.actual_outcome != null && (
        <div className="banner info small" style={{ marginBottom: 14 }}>
          Back-test record: this held-out applicant actually <b>{data.actual_outcome ? "defaulted" : "repaid"}</b>.
        </div>
      )}
      <Tabs<Tab> tabs={[{ key: "decision", label: "Decision" }, { key: "application", label: "Application" }, { key: "payload", label: "Model input" }, { key: "history", label: `Review & audit (${data.reviews.length})` }]} value={tab} onChange={setTab} />

      {tab === "decision" && (
        <div className="stack">
          <DecisionPanel r={r} term={data.term_months} label={data.ref} />
          {can("applications:review") && (
            <Card title="Underwriter decision">
              <div className="row" style={{ alignItems: "flex-start" }}>
                <div className="seg">
                  {(["APPROVE", "REFER", "DECLINE"] as DecisionCode[]).map((a) => (
                    <button key={a} className={a === action ? "on" : ""} onClick={() => setAction(a)}>{a}</button>
                  ))}
                </div>
                <textarea rows={2} placeholder="Note for the audit trail (required)" value={note} onChange={(e) => setNote(e.target.value)} style={{ flex: 1, minWidth: 240 }} />
                <button className="btn" disabled={busy || note.trim().length < 3} onClick={review}>Record decision</button>
              </div>
              {action !== r.decision && <p className="small" style={{ color: "var(--warn)", marginTop: 8 }}>This overrides the model recommendation ({r.decision}) and is tracked in the override rate.</p>}
              {msg && <p className="small muted" style={{ marginTop: 8 }}>{msg}</p>}
            </Card>
          )}
        </div>
      )}

      {tab === "application" && (
        <div className="grid g2">
          <Card title="Applicant">
            <dl className="kv">
              <dt>Name</dt><dd>{data.applicant_name}</dd>
              <dt>Email</dt><dd>{data.email_masked}</dd>
              <dt>Phone</dt><dd>{data.phone_masked}</dd>
              <dt>PAN</dt><dd>******{data.pan_last4}</dd>
              <dt>City</dt><dd>{data.city}</dd>
              <dt>Gender / age band</dt><dd>{data.gender} / {data.age_band} <span className="muted small">(audit only)</span></dd>
            </dl>
          </Card>
          <Card title="Loan request">
            <dl className="kv">
              <dt>Amount</dt><dd>{inr(data.amount)}</dd>
              <dt>Tenure</dt><dd>{data.term_months} months</dd>
              <dt>Purpose</dt><dd>{data.purpose}</dd>
              <dt>Annual income</dt><dd>{inr(data.income_annual)}</dd>
              <dt>Annuity / income</dt><dd>{pct(r.features.ANNUITY_INCOME_RATIO ?? null)}</dd>
              <dt>Bureau scores</dt><dd className="mono small">{["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"].map((k) => r.features[k] == null ? "—" : (r.features[k] as number).toFixed(2)).join(" / ")}</dd>
            </dl>
          </Card>
        </div>
      )}

      {tab === "payload" && (
        <div className="grid g2">
          <Card title="Payload sent to POST /v1/score"><pre className="code">{JSON.stringify(data.model_payload, null, 2)}</pre></Card>
          <Card title="Engineered features"><pre className="code">{JSON.stringify(r.features, null, 2)}</pre></Card>
        </div>
      )}

      {tab === "history" && (
        <div className="grid g2">
          <Card title="Reviews">
            {data.reviews.length === 0 && <p className="muted">No manual review yet.</p>}
            {data.reviews.map((rv) => (
              <div key={rv.id} style={{ padding: "8px 0", borderTop: "1px solid var(--line)" }}>
                <div className="row"><Badge>{rv.action}</Badge>{rv.overrides_model && <Badge tone="warn">override</Badge>}<span className="small muted">{rv.reviewer} · {dateTime(rv.at)}</span></div>
                <p style={{ margin: "6px 0 0" }}>{rv.note}</p>
              </div>
            ))}
          </Card>
          <Card title="Audit trail">
            <table><tbody>
              {data.audit.map((e, i) => (
                <tr key={i}><td className="small">{dateTime(e.at)}</td><td className="mono small">{e.action}</td><td className="small muted">{e.actor}</td></tr>
              ))}
            </tbody></table>
          </Card>
        </div>
      )}
    </>
  );
}
