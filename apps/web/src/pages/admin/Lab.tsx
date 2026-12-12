import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type { ScoreResult } from "../../api/types";
import DecisionPanel from "../../components/DecisionPanel";
import { Card, ErrorBox, Loading, PageHeader } from "../../components/ui";
import { inrShort } from "../../lib/format";
import { useApi } from "../../lib/useApi";

interface Scenario { kind: "device" | "phone"; token: string; members: number; defaulted: number; repaid: number }

const BASE = {
  gender: "F", age_years: 32, employment_years: 4 as number | null, income_type: "Working", education: "Secondary / secondary special",
  family_status: "Married", children: 1, region_rating: 2, income_annual: 480000, credit_amount: 300000, term_months: 36,
  ext_source_1: null as number | null, ext_source_2: 0.62 as number | null, ext_source_3: 0.58 as number | null,
  device_id: null as string | null, phone_hash: null as string | null, address_hash: null as string | null, co_borrower_id: null as number | null,
};
type Inputs = typeof BASE;

const PRESETS: { label: string; v: Partial<Inputs> }[] = [
  { label: "Salaried, strong bureau", v: { age_years: 38, employment_years: 11, income_annual: 1450000, credit_amount: 900000, ext_source_1: 0.72, ext_source_2: 0.7, ext_source_3: 0.74, device_id: null, phone_hash: null } },
  { label: "Young, thin file", v: { age_years: 23, employment_years: 1, income_annual: 360000, credit_amount: 350000, term_months: 48, ext_source_1: null, ext_source_2: 0.45, ext_source_3: null, device_id: null, phone_hash: null } },
  { label: "High EMI burden", v: { age_years: 44, employment_years: 6, income_annual: 420000, credit_amount: 650000, term_months: 24, ext_source_1: null, ext_source_2: 0.52, ext_source_3: 0.5 } },
  { label: "Pensioner", v: { age_years: 64, employment_years: null, income_type: "Pensioner", income_annual: 400000, credit_amount: 150000, term_months: 24, ext_source_1: 0.66, ext_source_2: 0.63, ext_source_3: 0.7 } },
];

function Slider({ label, value, min, max, step, fmt, onChange, nullable }: {
  label: string; value: number | null; min: number; max: number; step: number; fmt?: (v: number) => string;
  onChange: (v: number | null) => void; nullable?: boolean;
}) {
  return (
    <div style={{ marginBottom: 10 }}>
      <div className="row between small">
        <span style={{ color: "var(--ink-2)" }}>{label}</span>
        <span className="row" style={{ gap: 6 }}>
          <b className="mono">{value == null ? "missing" : fmt ? fmt(value) : value}</b>
          {nullable && <button className="btn ghost sm" style={{ padding: "0 6px" }} onClick={() => onChange(value == null ? (min + max) / 2 : null)}>{value == null ? "set" : "clear"}</button>}
        </span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value ?? min} disabled={value == null} onChange={(e) => onChange(+e.target.value)} />
    </div>
  );
}

export default function Lab() {
  const [v, setV] = useState<Inputs>(BASE);
  const [res, setRes] = useState<ScoreResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const scen = useApi<Scenario[]>("/admin/graph/scenarios");
  const seq = useRef(0);
  const set = <K extends keyof Inputs>(k: K, val: Inputs[K]) => setV((s) => ({ ...s, [k]: val }));

  useEffect(() => {
    const my = ++seq.current;
    const t = setTimeout(async () => {
      try {
        const r = await api<ScoreResult>("/admin/simulate", { body: v });
        if (my === seq.current) { setRes(r); setErr(null); }
      } catch (e) {
        if (my === seq.current) setErr((e as Error).message);
      }
    }, 180);
    return () => clearTimeout(t);
  }, [v]);

  return (
    <>
      <PageHeader title="Decision lab" sub="Score hypothetical applicants against the live production model. Nothing here is stored. Use it to see how each input, and links to other applicants, move the decision." />
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 340px) minmax(0, 1fr)" }}>
        <div className="stack">
          <Card title="Presets">
            <div className="row">{PRESETS.map((p) => <button key={p.label} className="btn ghost sm" onClick={() => setV({ ...BASE, ...p.v })}>{p.label}</button>)}</div>
          </Card>
          <Card title="Applicant">
            <Slider label="Age" value={v.age_years} min={21} max={70} step={1} fmt={(x) => `${x} yrs`} onChange={(x) => set("age_years", x ?? 30)} />
            <Slider label="Employment tenure" value={v.employment_years} min={0} max={30} step={0.5} fmt={(x) => `${x} yrs`} nullable onChange={(x) => set("employment_years", x)} />
            <label className="field" style={{ marginBottom: 10 }}>Income type
              <select value={v.income_type} onChange={(e) => set("income_type", e.target.value)}>{["Working", "Commercial associate", "State servant", "Pensioner"].map((x) => <option key={x}>{x}</option>)}</select>
            </label>
            <Slider label="Annual income" value={v.income_annual} min={120000} max={3000000} step={10000} fmt={inrShort} onChange={(x) => set("income_annual", x ?? 400000)} />
            <Slider label="Loan amount" value={v.credit_amount} min={25000} max={2500000} step={5000} fmt={inrShort} onChange={(x) => set("credit_amount", x ?? 200000)} />
            <Slider label="Tenure" value={v.term_months} min={6} max={84} step={6} fmt={(x) => `${x} mo`} onChange={(x) => set("term_months", x ?? 36)} />
            <Slider label="Region rating" value={v.region_rating} min={1} max={3} step={1} onChange={(x) => set("region_rating", x ?? 2)} />
          </Card>
          <Card title="Bureau scores">
            {(["ext_source_1", "ext_source_2", "ext_source_3"] as const).map((k, i) => (
              <Slider key={k} label={`EXT_SOURCE_${i + 1}`} value={v[k]} min={0} max={1} step={0.01} fmt={(x) => x.toFixed(2)} nullable onChange={(x) => set(k, x)} />
            ))}
          </Card>
          <Card title="Relational identifiers">
            <p className="small muted">Attach the applicant to an existing shared device or phone. These tokens come from the training graph, and their known members defaulted.</p>
            {scen.loading && <Loading rows={1} />}
            <div className="stack" style={{ gap: 6 }}>
              {scen.data?.map((s) => {
                const on = (s.kind === "device" ? v.device_id : v.phone_hash) === s.token;
                return (
                  <button key={s.token} className={`btn ${on ? "" : "ghost"} sm`} style={{ justifyContent: "space-between" }}
                    onClick={() => set(s.kind === "device" ? "device_id" : "phone_hash", on ? null : s.token)}>
                    <span className="mono">{s.kind} {s.token.slice(-6)}</span>
                    <span>{s.members} linked · {s.defaulted} defaulted</span>
                  </button>
                );
              })}
            </div>
            {(v.device_id || v.phone_hash) && <button className="btn ghost sm" style={{ marginTop: 8 }} onClick={() => setV((s) => ({ ...s, device_id: null, phone_hash: null }))}>Detach all</button>}
          </Card>
        </div>
        <div>
          {err && <ErrorBox error={err} />}
          {!res && !err && <Loading rows={4} />}
          {res && <DecisionPanel r={res} term={v.term_months} label="what-if" />}
        </div>
      </div>
    </>
  );
}
