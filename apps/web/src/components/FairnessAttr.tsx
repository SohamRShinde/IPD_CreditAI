import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { pct } from "../lib/format";
import { Badge, Card } from "./ui";

export interface FairnessAttribute {
  groups: { group: string; n: number; approval_rate: number; approval_rate_repaid?: number | null; default_rate?: number }[];
  disparate_impact_ratio: number | null;
  demographic_parity_difference: number | null;
  equal_opportunity_gap?: number | null;
  flagged: boolean;
}

const NAMES: Record<string, string> = { CODE_GENDER: "Gender", AGE_BAND: "Age band" };

const GROUP_ORDER = ["< 25", "25-34", "35-49", "50+", "F", "M"];
const rank = (g: string) => (GROUP_ORDER.includes(g) ? GROUP_ORDER.indexOf(g) : 99);

export default function FairnessAttr({ name, a: raw, dirT = 0.8, dpdT = 0.1 }: { name: string; a: FairnessAttribute; dirT?: number; dpdT?: number }) {
  const a = { ...raw, groups: [...raw.groups].sort((x, y) => rank(x.group) - rank(y.group)) };
  const max = Math.max(...a.groups.map((g) => g.approval_rate), 0);
  const dirOk = a.disparate_impact_ratio == null || a.disparate_impact_ratio >= dirT;
  const dpdOk = a.demographic_parity_difference == null || a.demographic_parity_difference <= dpdT;
  return (
    <Card title={`Approval rate by ${(NAMES[name] ?? name).toLowerCase()}`} actions={<Badge tone={a.flagged ? "flag" : "ok"}>{a.flagged ? "Flagged" : "Pass"}</Badge>}>
      <ResponsiveContainer width="100%" height={40 + a.groups.length * 38}>
        <BarChart data={a.groups} layout="vertical" margin={{ left: 0, right: 40, top: 6 }}>
          <CartesianGrid horizontal={false} />
          <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="group" width={60} tickLine={false} axisLine={false} />
          <Tooltip formatter={(v: number) => pct(v)} cursor={{ fill: "var(--panel-2)" }} />
          <ReferenceLine x={max * dirT} stroke="var(--warn)" strokeDasharray="4 3" label={{ value: "0.80 × max", position: "top", fill: "var(--warn)", fontSize: 10 }} />
          <Bar dataKey="approval_rate" radius={[0, 3, 3, 0]} name="Approval rate" label={{ position: "right", formatter: (v: number) => pct(v), fontSize: 11, fill: "var(--ink-2)" }}>
            {a.groups.map((g) => <Cell key={g.group} fill={g.approval_rate < max * dirT ? "var(--bad)" : "var(--c1)"} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="grid g3" style={{ marginTop: 10 }}>
        <div className="stat tile"><div className="k">Disparate impact ratio</div><div className="v" style={{ color: dirOk ? "var(--good)" : "var(--bad)" }}>{a.disparate_impact_ratio?.toFixed(3) ?? "—"}</div><div className="s">≥ {dirT}</div></div>
        <div className="stat tile"><div className="k">Parity difference</div><div className="v" style={{ color: dpdOk ? "var(--good)" : "var(--bad)" }}>{a.demographic_parity_difference?.toFixed(3) ?? "—"}</div><div className="s">≤ {dpdT}</div></div>
        <div className="stat tile"><div className="k">Equal-opportunity gap</div><div className="v">{a.equal_opportunity_gap?.toFixed(3) ?? "—"}</div><div className="s">among repayers</div></div>
      </div>
      {a.groups[0]?.default_rate != null && (
        <table style={{ marginTop: 12 }}>
          <thead><tr><th>Group</th><th className="n">n</th><th className="n">Approval</th><th className="n">Approval (repayers)</th><th className="n">Observed default</th></tr></thead>
          <tbody>{a.groups.map((g) => (
            <tr key={g.group}><td>{g.group}</td><td className="n">{g.n.toLocaleString("en-IN")}</td><td className="n">{pct(g.approval_rate)}</td>
              <td className="n">{pct(g.approval_rate_repaid ?? null)}</td><td className="n">{pct(g.default_rate ?? null)}</td></tr>
          ))}</tbody>
        </table>
      )}
    </Card>
  );
}
