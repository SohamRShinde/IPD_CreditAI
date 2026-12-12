import { useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../../api/client";
import { Card } from "../../components/ui";
import { emi, inr } from "../../lib/format";
import PublicShell from "./PublicShell";

const INCOME_TYPES = ["Working", "Commercial associate", "State servant", "Pensioner"];
const EDUCATION = ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"];
const FAMILY = ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"];
const PURPOSES = ["personal", "home renovation", "education", "medical", "wedding", "consumer durable", "debt consolidation"];

/** Stable per-browser fingerprint (demo stand-in for a device-intelligence SDK). */
function deviceFingerprint(): string {
  const parts = [navigator.userAgent, navigator.language, screen.width, screen.height, Intl.DateTimeFormat().resolvedOptions().timeZone];
  let h = 2166136261;
  for (const ch of parts.join("|")) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); }
  return "fp-" + (h >>> 0).toString(16).padStart(8, "0");
}

const INITIAL = {
  full_name: "", email: "", phone: "", pan: "", date_of_birth: "1994-06-15", gender: "F",
  address_line: "", city: "Mumbai", pincode: "400001",
  income_type: "Working", employment_years: 4, education: "Higher education", family_status: "Single / not married", children: 0,
  income_annual: 720000, loan_amount: 400000, term_months: 36, purpose: "personal",
  co_applicant_ref: "", consent_bureau: false,
};
type FormState = typeof INITIAL;

// Defined at module level: a component declared inside Apply would remount its inputs on every keystroke.
function F({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <label className="field">{label}{children}{hint && <span className="hint">{hint}</span>}</label>;
}

const STEPS = ["About you", "Work & income", "Your loan", "Review & consent"];

export default function Apply() {
  const [f, setF] = useState<FormState>(INITIAL);
  const [step, setStep] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nav = useNavigate();
  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => setF((s) => ({ ...s, [k]: v }));

  const stepErrors = useMemo(() => {
    const e: string[] = [];
    if (step === 0) {
      if (f.full_name.trim().length < 2) e.push("Enter your full name");
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(f.email)) e.push("Enter a valid email");
      if (!/^\d{10}$/.test(f.phone.replace(/\D/g, "").slice(-10))) e.push("Enter a 10-digit mobile number");
      if (!/^[A-Za-z]{5}\d{4}[A-Za-z]$/.test(f.pan)) e.push("PAN must look like ABCDE1234F");
      if (f.address_line.trim().length < 4) e.push("Enter your address");
      if (!/^[1-9]\d{5}$/.test(f.pincode)) e.push("Enter a 6-digit PIN code");
    }
    if (step === 3 && !f.consent_bureau) e.push("Bureau consent is required");
    return e;
  }, [f, step]);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const body = {
        ...f,
        phone: f.phone.replace(/\D/g, "").slice(-10),
        pan: f.pan.toUpperCase(),
        employment_years: f.income_type === "Pensioner" ? null : Number(f.employment_years),
        co_applicant_ref: f.co_applicant_ref || null,
        device_fingerprint: deviceFingerprint(),
      };
      const res = await api<{ ref: string }>("/applications", { body });
      nav(`/status/${res.ref}`, { state: res });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <PublicShell>
      <div style={{ maxWidth: 760, margin: "12px auto 0" }}>
        <h1>Apply for a personal loan</h1>
        <p className="sub" style={{ marginBottom: 18 }}>Step {step + 1} of 4 · {STEPS[step]}</p>
        <div className="steps">{STEPS.map((s, i) => <div key={s} className={i <= step ? "on" : ""} />)}</div>
        <Card>
          {step === 0 && (
            <div className="form-grid">
              <F label="Full name"><input value={f.full_name} onChange={(e) => set("full_name", e.target.value)} autoComplete="name" /></F>
              <F label="Email"><input type="email" value={f.email} onChange={(e) => set("email", e.target.value)} autoComplete="email" /></F>
              <F label="Mobile number"><input value={f.phone} onChange={(e) => set("phone", e.target.value)} inputMode="tel" placeholder="98xxxxxxxx" /></F>
              <F label="PAN" hint="Used only to fetch your credit bureau file"><input value={f.pan} onChange={(e) => set("pan", e.target.value.toUpperCase())} maxLength={10} placeholder="ABCDE1234F" /></F>
              <F label="Date of birth"><input type="date" value={f.date_of_birth} onChange={(e) => set("date_of_birth", e.target.value)} /></F>
              <F label="Gender" hint="Collected for fairness monitoring only; never used to decide"><select value={f.gender} onChange={(e) => set("gender", e.target.value)}><option value="F">Female</option><option value="M">Male</option></select></F>
              <F label="Address"><input value={f.address_line} onChange={(e) => set("address_line", e.target.value)} autoComplete="street-address" /></F>
              <div className="form-grid" style={{ gap: 10 }}>
                <F label="City"><input value={f.city} onChange={(e) => set("city", e.target.value)} /></F>
                <F label="PIN code"><input value={f.pincode} onChange={(e) => set("pincode", e.target.value)} inputMode="numeric" maxLength={6} /></F>
              </div>
            </div>
          )}
          {step === 1 && (
            <div className="form-grid">
              <F label="Income type"><select value={f.income_type} onChange={(e) => set("income_type", e.target.value)}>{INCOME_TYPES.map((x) => <option key={x}>{x}</option>)}</select></F>
              <F label="Years with current employer"><input type="number" min={0} max={50} step={0.5} disabled={f.income_type === "Pensioner"} value={f.income_type === "Pensioner" ? "" : f.employment_years} onChange={(e) => set("employment_years", +e.target.value)} /></F>
              <F label="Annual income (₹)"><input type="number" min={50000} step={10000} value={f.income_annual} onChange={(e) => set("income_annual", +e.target.value)} /></F>
              <F label="Education"><select value={f.education} onChange={(e) => set("education", e.target.value)}>{EDUCATION.map((x) => <option key={x}>{x}</option>)}</select></F>
              <F label="Family status"><select value={f.family_status} onChange={(e) => set("family_status", e.target.value)}>{FAMILY.map((x) => <option key={x}>{x}</option>)}</select></F>
              <F label="Children"><input type="number" min={0} max={10} value={f.children} onChange={(e) => set("children", +e.target.value)} /></F>
            </div>
          )}
          {step === 2 && (
            <div className="stack">
              <label className="field">Loan amount <b className="num" style={{ color: "var(--ink)" }}>{inr(f.loan_amount)}</b>
                <input type="range" min={25000} max={2500000} step={5000} value={f.loan_amount} onChange={(e) => set("loan_amount", +e.target.value)} />
              </label>
              <label className="field">Tenure <b className="num" style={{ color: "var(--ink)" }}>{f.term_months} months</b>
                <input type="range" min={6} max={84} step={6} value={f.term_months} onChange={(e) => set("term_months", +e.target.value)} />
              </label>
              <div className="form-grid">
                <F label="Purpose"><select value={f.purpose} onChange={(e) => set("purpose", e.target.value)}>{PURPOSES.map((x) => <option key={x}>{x}</option>)}</select></F>
                <F label="Co-applicant reference (optional)" hint="Existing customer ID of a co-borrower"><input value={f.co_applicant_ref} onChange={(e) => set("co_applicant_ref", e.target.value)} inputMode="numeric" /></F>
              </div>
              <div className="banner info small">
                Indicative EMI at 14% p.a.: <b>{inr(emi(f.loan_amount, 0.14, f.term_months))}</b> per month ·
                {" "}{((emi(f.loan_amount, 0.14, f.term_months) * 12) / f.income_annual * 100).toFixed(0)}% of your income
              </div>
            </div>
          )}
          {step === 3 && (
            <div className="stack">
              <dl className="kv">
                <dt>Applicant</dt><dd>{f.full_name} · {f.email}</dd>
                <dt>Income</dt><dd>{inr(f.income_annual)} / year · {f.income_type}</dd>
                <dt>Loan</dt><dd>{inr(f.loan_amount)} over {f.term_months} months for {f.purpose}</dd>
              </dl>
              <label className="row" style={{ alignItems: "flex-start", flexWrap: "nowrap" }}>
                <input type="checkbox" checked={f.consent_bureau} onChange={(e) => set("consent_bureau", e.target.checked)} style={{ marginTop: 3 }} />
                <span className="small">I consent to CreditAI fetching my credit report and checking my phone, device and address against other applications to prevent fraud. I understand the decision is automated and that I can ask for a human review.</span>
              </label>
            </div>
          )}

          {stepErrors.length > 0 && <ul className="error" style={{ paddingLeft: 18 }}>{stepErrors.map((e) => <li key={e}>{e}</li>)}</ul>}
          {error && <div className="banner bad" style={{ marginTop: 12 }}>{error}</div>}
          <div className="row between" style={{ marginTop: 18 }}>
            <button className="btn ghost" disabled={step === 0 || busy} onClick={() => setStep(step - 1)}>Back</button>
            {step < 3 ? (
              <button className="btn" disabled={stepErrors.length > 0} onClick={() => setStep(step + 1)}>Continue</button>
            ) : (
              <button className="btn" disabled={stepErrors.length > 0 || busy} onClick={submit}>{busy ? "Assessing…" : "Submit application"}</button>
            )}
          </div>
        </Card>
      </div>
    </PublicShell>
  );
}
