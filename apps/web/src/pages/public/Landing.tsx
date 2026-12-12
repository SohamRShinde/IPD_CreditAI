import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Card } from "../../components/ui";
import { emi, inr } from "../../lib/format";
import PublicShell from "./PublicShell";

export default function Landing() {
  const [amount, setAmount] = useState(300000);
  const [term, setTerm] = useState(36);
  const [ref, setRef] = useState("");
  const nav = useNavigate();
  return (
    <PublicShell>
      <section className="hero">
        <div>
          <span className="badge info">Instant, explainable decisions</span>
          <h1 style={{ marginTop: 14 }}>A fair price for your loan, and a clear reason for every decision.</h1>
          <p className="lead">
            Apply in four short steps. Our model estimates your risk, prices the loan to match it, and tells you
            exactly which factors mattered most if we can’t approve you straight away.
          </p>
          <div className="row">
            <Link to="/apply" className="btn">Start application</Link>
            <a href="#how" className="btn ghost">How decisions are made</a>
          </div>
        </div>
        <Card title="Estimate your EMI">
          <div className="stack" style={{ gap: 14 }}>
            <label className="field">Loan amount <b className="num" style={{ color: "var(--ink)" }}>{inr(amount)}</b>
              <input type="range" min={25000} max={2500000} step={5000} value={amount} onChange={(e) => setAmount(+e.target.value)} />
            </label>
            <label className="field">Tenure <b className="num" style={{ color: "var(--ink)" }}>{term} months</b>
              <input type="range" min={6} max={84} step={6} value={term} onChange={(e) => setTerm(+e.target.value)} />
            </label>
            <div className="grid g2">
              <div className="stat tile"><div className="k">From (10.5% p.a.)</div><div className="v">{inr(emi(amount, 0.105, term))}</div><div className="s">per month</div></div>
              <div className="stat tile"><div className="k">Typical (14% p.a.)</div><div className="v">{inr(emi(amount, 0.14, term))}</div><div className="s">per month</div></div>
            </div>
            <p className="small muted">Your actual rate depends on your risk profile and is shown with your decision.</p>
          </div>
        </Card>
      </section>

      <section id="how" className="grid g3" style={{ marginTop: 12 }}>
        {[
          ["1 · Assess", "We combine your application with your credit bureau file and check for links to other applications (shared phone, device or address) that are a common sign of fraud."],
          ["2 · Price", "A calibrated probability of default sets your rate: cost of funds, operating cost and margin, plus a charge that covers expected credit loss."],
          ["3 · Explain", "Every decision comes with plain-language reason codes. Referred applications are reviewed by a credit officer within 24 hours."],
        ].map(([t, d]) => (
          <Card key={t} title={t}><p className="muted" style={{ margin: 0 }}>{d}</p></Card>
        ))}
      </section>

      <section style={{ marginTop: 16 }}>
        <Card title="Track an application">
          <form className="row" onSubmit={(e) => { e.preventDefault(); if (ref.trim()) nav(`/status/${ref.trim().toUpperCase()}`); }}>
            <input placeholder="Reference, e.g. CA-2612-1A2B3C" value={ref} onChange={(e) => setRef(e.target.value)} style={{ maxWidth: 320 }} />
            <button className="btn ghost" type="submit">Check status</button>
          </form>
        </Card>
      </section>
    </PublicShell>
  );
}
