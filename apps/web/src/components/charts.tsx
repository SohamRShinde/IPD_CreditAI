import { useMemo } from "react";
import type { Contribution } from "../api/types";

const cssVar = (name: string) => `var(${name})`;

/** SHAP waterfall in log-odds: base value -> grouped contributions -> model output. */
export function ShapWaterfall({ base, contributions, pd, limit = 9 }: {
  base: number; contributions: Contribution[]; pd?: number; limit?: number;
}) {
  const items = useMemo(() => {
    const top = contributions.slice(0, limit);
    const rest = contributions.slice(limit).reduce((s, c) => s + c.value, 0);
    return Math.abs(rest) > 1e-4 ? [...top, { group: "other", code: "", label: "Other factors", value: rest, features: [] }] : top;
  }, [contributions, limit]);
  const W = 560, rowH = 26, top = 6, L = 170, R = W - 16;
  let cum = base;
  const pts = [base];
  items.forEach((i) => { cum += i.value; pts.push(cum); });
  const out = cum;
  const lo = Math.min(...pts) - 0.25, hi = Math.max(...pts) + 0.25;
  const X = (x: number) => L + ((x - lo) / (hi - lo)) * (R - L);
  const H = top + rowH * (items.length + 2) + 6;
  let c = base;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="SHAP waterfall">
      <text x={L - 8} y={top + 17} textAnchor="end" fontSize={11} fill={cssVar("--ink-3")}>Base value E[f(x)]</text>
      <rect x={X(base) - 1} y={top + 5} width={2.5} height={16} fill={cssVar("--ink-3")} />
      <text x={X(base) + 6} y={top + 17} fontSize={10.5} fill={cssVar("--ink-3")} fontFamily="var(--mono)">{base.toFixed(2)}</text>
      {items.map((it, i) => {
        const y = top + rowH * (i + 1);
        const a = X(c), b = X(c + it.value);
        c += it.value;
        const pos = it.value > 0;
        const lx = pos ? Math.max(a, b) + 5 : Math.min(a, b) - 5;
        return (
          <g key={it.group}>
            <title>{it.features.map((f) => `${f.label}: ${f.value >= 0 ? "+" : ""}${f.value.toFixed(3)}`).join("\n")}</title>
            <text x={L - 8} y={y + 17} textAnchor="end" fontSize={11.5} fill={cssVar("--ink-2")}>
              {it.code && <tspan fill={cssVar("--ink-3")} fontFamily="var(--mono)" fontSize={10}>{it.code} </tspan>}
              {it.label}
            </text>
            <line x1={a} x2={a} y1={y - 3} y2={y + 5} stroke={cssVar("--line")} />
            <rect x={Math.min(a, b)} y={y + 5} width={Math.max(1.5, Math.abs(b - a))} height={16} rx={3}
              fill={pos ? cssVar("--bad") : cssVar("--good")} />
            <text x={lx} y={y + 17} textAnchor={pos ? "start" : "end"} fontSize={10.5} fill={cssVar("--ink-2")} fontFamily="var(--mono)">
              {pos ? "+" : ""}{it.value.toFixed(2)}
            </text>
          </g>
        );
      })}
      {(() => {
        const y = top + rowH * (items.length + 1);
        const xo = X(out);
        const right = xo > R - 120;
        return (
          <g>
            <line x1={L} x2={R} y1={y + 2} y2={y + 2} stroke={cssVar("--line")} />
            <text x={L - 8} y={y + 19} textAnchor="end" fontSize={11.5} fontWeight={600} fill={cssVar("--ink")}>Model output f(x)</text>
            <rect x={xo - 1.5} y={y + 7} width={3} height={16} fill={cssVar("--ink")} />
            <text x={right ? xo - 7 : xo + 7} y={y + 19} textAnchor={right ? "end" : "start"} fontSize={11} fill={cssVar("--ink")} fontFamily="var(--mono)">
              {out.toFixed(2)} log-odds{pd != null ? ` → PD ${(pd * 100).toFixed(1)}%` : ""}
            </text>
          </g>
        );
      })()}
    </svg>
  );
}

/* --------------------------------------------------------------------------------- force graph */
export interface GNode { id: number; hop?: number; outcome: string; label?: string; root?: boolean }
export interface GEdge { source: number; target: number; type: string }

const EDGE_COLORS: Record<string, string> = { device: "--c2", phone: "--c5", address: "--c4", coborrower: "--c1" };

function layout(nodes: GNode[], edges: GEdge[], W: number, H: number) {
  const pos = new Map<number, { x: number; y: number; vx: number; vy: number }>();
  const n = nodes.length;
  nodes.forEach((nd, i) => {
    const a = (i / Math.max(n, 1)) * Math.PI * 2;
    const r = nd.root ? 0 : 60 + (nd.hop ?? 1) * 55;
    pos.set(nd.id, { x: W / 2 + Math.cos(a) * r, y: H / 2 + Math.sin(a) * r * 0.7, vx: 0, vy: 0 });
  });
  for (let it = 0; it < 260; it++) {
    const alpha = 1 - it / 260;
    for (let i = 0; i < n; i++) {
      const a = pos.get(nodes[i].id)!;
      for (let j = i + 1; j < n; j++) {
        const b = pos.get(nodes[j].id)!;
        let dx = a.x - b.x, dy = a.y - b.y;
        const d2 = Math.max(dx * dx + dy * dy, 25);
        const f = (1600 / d2) * alpha;
        dx *= f / Math.sqrt(d2); dy *= f / Math.sqrt(d2);
        a.vx += dx; a.vy += dy; b.vx -= dx; b.vy -= dy;
      }
    }
    edges.forEach((e) => {
      const a = pos.get(e.source), b = pos.get(e.target);
      if (!a || !b) return;
      const dx = b.x - a.x, dy = b.y - a.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = ((d - 70) / d) * 0.06 * alpha;
      a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
    });
    nodes.forEach((nd) => {
      const p = pos.get(nd.id)!;
      p.vx += (W / 2 - p.x) * 0.004 * alpha;
      p.vy += (H / 2 - p.y) * 0.006 * alpha;
      if (nd.root) { p.x = W / 2; p.y = H / 2; p.vx = p.vy = 0; return; }
      p.x = Math.min(W - 18, Math.max(18, p.x + p.vx * 0.5));
      p.y = Math.min(H - 18, Math.max(18, p.y + p.vy * 0.5));
      p.vx *= 0.6; p.vy *= 0.6;
    });
  }
  return pos;
}

export function NeighbourhoodGraph({ nodes, edges, height = 320, dim }: { nodes: GNode[]; edges: GEdge[]; height?: number; dim?: boolean }) {
  const W = 620, H = height;
  const pos = useMemo(() => layout(nodes, edges, W, H), [nodes, edges, H]);
  const fill = (o: string, root?: boolean) => root ? cssVar("--accent") : o === "defaulted" ? cssVar("--bad") : o === "repaid" ? cssVar("--good") : cssVar("--c3");
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Applicant neighbourhood graph" style={{ opacity: dim ? 0.55 : 1 }}>
        {edges.map((e, i) => {
          const a = pos.get(e.source), b = pos.get(e.target);
          if (!a || !b) return null;
          return <line key={i} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={cssVar(EDGE_COLORS[e.type] ?? "--c3")} strokeWidth={1.6} strokeOpacity={0.75} />;
        })}
        {nodes.map((nd) => {
          const p = pos.get(nd.id)!;
          return (
            <g key={nd.id}>
              <title>{`${nd.label ?? nd.id} · ${nd.outcome}`}</title>
              <circle cx={p.x} cy={p.y} r={nd.root ? 13 : nd.hop === 2 ? 6 : 9} fill={fill(nd.outcome, nd.root)}
                stroke={cssVar("--panel")} strokeWidth={2} />
              {nd.root && <text x={p.x} y={p.y + 28} textAnchor="middle" fontSize={11} fontWeight={600} fill={cssVar("--ink")}>{nd.label ?? nd.id}</text>}
            </g>
          );
        })}
        {nodes.length <= 1 && <text x={W / 2} y={H / 2 - 30} textAnchor="middle" fontSize={12} fill={cssVar("--ink-3")}>No shared identifiers with other applicants</text>}
      </svg>
      <div className="legend">
        <span><i style={{ background: "var(--accent)" }} />this applicant</span>
        <span><i style={{ background: "var(--bad)" }} />defaulted</span>
        <span><i style={{ background: "var(--good)" }} />repaid</span>
        <span><i style={{ background: "var(--c3)" }} />outcome unknown</span>
        <span style={{ marginLeft: 8 }}>edges:</span>
        {Object.entries(EDGE_COLORS).map(([k, v]) => <span key={k}><i style={{ background: `var(${v})`, height: 3 }} />{k}</span>)}
      </div>
    </div>
  );
}

/** Star layout around a scored applicant from the scoring response (no second-hop data). */
export function starFromSummary(rootLabel: string, neighbours: { applicant_id: number; via: string[]; outcome: string }[]) {
  const nodes: GNode[] = [{ id: -1, outcome: "unknown", root: true, label: rootLabel, hop: 0 }];
  const edges: GEdge[] = [];
  neighbours.forEach((n) => {
    nodes.push({ id: n.applicant_id, outcome: n.outcome, hop: 1 });
    n.via.forEach((t) => edges.push({ source: -1, target: n.applicant_id, type: t }));
  });
  return { nodes, edges };
}
