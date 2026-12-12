import { Link, useParams } from "react-router-dom";
import { Card, ErrorBox, Loading } from "../../components/ui";
import { dateTime, inr, pct } from "../../lib/format";
import { useApi } from "../../lib/useApi";
import PublicShell from "./PublicShell";

interface Result {
  ref: string; status: string; decision: string; message: string; submitted_at: string; reasons: string[];
  offer: { amount: number; term_months: number; interest_rate: number; emi: number } | null;
}

const TONE: Record<string, string> = { APPROVE: "good", REFER: "warn", DECLINE: "bad" };
const TITLE: Record<string, string> = { APPROVE: "Approved in principle", REFER: "Under review", DECLINE: "Not approved" };

export default function Status() {
  const { ref = "" } = useParams();
  const { data, error, loading } = useApi<Result>(`/applications/${ref}`);
  return (
    <PublicShell>
      <div style={{ maxWidth: 640, margin: "12px auto 0" }} className="stack">
        {loading && <Loading />}
        {error && <ErrorBox error={error} />}
        {data && (
          <>
            <div className={`banner ${TONE[data.status]}`} style={{ padding: 18 }}>
              <div className="muted small mono">{data.ref} · submitted {dateTime(data.submitted_at)}</div>
              <div style={{ fontSize: 24, fontWeight: 700, color: `var(--${TONE[data.status]})`, margin: "4px 0" }}>{TITLE[data.status]}</div>
              <div>{data.message}</div>
            </div>
            {data.offer && (
              <Card title={data.status === "APPROVE" ? "Your offer" : "Provisional offer (subject to review)"}>
                <div className="grid g4">
                  <div className="stat tile"><div className="k">Amount</div><div className="v">{inr(data.offer.amount)}</div></div>
                  <div className="stat tile"><div className="k">Tenure</div><div className="v">{data.offer.term_months} mo</div></div>
                  <div className="stat tile"><div className="k">Interest rate</div><div className="v">{pct(data.offer.interest_rate, 2)}</div></div>
                  <div className="stat tile"><div className="k">Monthly EMI</div><div className="v">{inr(data.offer.emi)}</div></div>
                </div>
              </Card>
            )}
            {data.reasons.length > 0 && (
              <Card title={data.status === "DECLINE" ? "Principal reasons for this decision" : "What our team will look at"}>
                <ol style={{ margin: 0, paddingLeft: 20 }}>{data.reasons.map((r) => <li key={r} style={{ padding: "3px 0" }}>{r}</li>)}</ol>
                <p className="small muted" style={{ marginTop: 10 }}>
                  You may request a manual review or a copy of the credit report used, quoting your reference number.
                </p>
              </Card>
            )}
            <Link to="/" className="btn ghost" style={{ alignSelf: "flex-start" }}>Back to home</Link>
          </>
        )}
      </div>
    </PublicShell>
  );
}
