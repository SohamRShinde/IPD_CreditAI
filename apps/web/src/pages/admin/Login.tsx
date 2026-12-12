import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Logo } from "../../components/Icon";
import { Card } from "../../components/ui";
import { useAuth } from "../../lib/auth";

const DEMO = [
  { email: "admin@creditai.local", role: "Administrator" },
  { email: "underwriter@creditai.local", role: "Underwriter" },
  { email: "risk@creditai.local", role: "Risk analyst" },
];

export default function Login() {
  const { user, login } = useAuth();
  const [email, setEmail] = useState(DEMO[0].email);
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const nav = useNavigate();
  const from = (useLocation().state as { from?: string } | null)?.from ?? "/admin";
  if (user) return <Navigate to={from} replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
      nav(from, { replace: true });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", padding: 16 }}>
      <div style={{ width: "100%", maxWidth: 380 }}>
        <div className="brand" style={{ justifyContent: "center", paddingBottom: 18 }}><Logo /><div>CreditAI<small>Underwriting console</small></div></div>
        <Card>
          <form className="stack" style={{ gap: 12 }} onSubmit={submit}>
            <label className="field">Email<input value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="username" /></label>
            <label className="field">Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" /></label>
            {error && <div className="error">{error}</div>}
            <button className="btn" disabled={busy || !password} type="submit" style={{ justifyContent: "center" }}>{busy ? "Signing in…" : "Sign in"}</button>
          </form>
        </Card>
        <div className="card" style={{ marginTop: 12, fontSize: 12.5 }}>
          <h3>Development accounts</h3>
          {DEMO.map((d) => (
            <button key={d.email} className="btn ghost sm" style={{ margin: "0 6px 6px 0" }} onClick={() => setEmail(d.email)}>{d.role}</button>
          ))}
          <p className="muted small" style={{ margin: "4px 0 0" }}>Password is the <code>SEED_PASSWORD</code> from <code>.env</code> (see README).</p>
        </div>
      </div>
    </div>
  );
}
