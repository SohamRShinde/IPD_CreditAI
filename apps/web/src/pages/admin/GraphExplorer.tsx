import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { NeighbourhoodGraph, type GEdge, type GNode } from "../../components/charts";
import { Badge, Card, ErrorBox, Loading, PageHeader } from "../../components/ui";
import { useApi } from "../../lib/useApi";

interface Hood { root: number; nodes: GNode[]; edges: GEdge[] }
interface Scenario { kind: string; token: string; members: number; defaulted: number; repaid: number }

export default function GraphExplorer() {
  const [params, setParams] = useSearchParams();
  const id = params.get("id");
  const [input, setInput] = useState(id ?? "");
  const hood = useApi<Hood>(id ? `/admin/graph/neighbourhood/${id}` : null);
  const scen = useApi<Scenario[]>("/admin/graph/scenarios");
  const [pick, setPick] = useState<string | null>(null);
  const sample = useApi<{ items: { model_payload: { applicant_id?: number; device_id?: string; phone_hash?: string } }[] }>(
    "/admin/applications", { size: 200 });

  // find a seeded applicant that uses a scenario token so the explorer has a starting point
  const seededIds = (sample.data?.items ?? []).map((a) => a.model_payload.applicant_id).filter(Boolean) as number[];
  const nodes = hood.data ? hood.data.nodes.map((n) => ({ ...n, root: n.id === hood.data!.root, label: String(n.id) })) : [];
  const counts = nodes.reduce((acc, n) => ({ ...acc, [n.outcome]: (acc[n.outcome] ?? 0) + 1 }), {} as Record<string, number>);

  const go = (v: string) => { if (v.trim()) setParams({ id: v.trim() }); };

  return (
    <>
      <PageHeader title="Graph explorer" sub="Two-hop neighbourhood of any applicant in the training graph. Edges are shared devices, phone numbers, addresses and co-borrower links. Outcomes shown are those known at training time." />
      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1fr) 300px" }}>
        <Card title={id ? `Applicant ${id}` : "Choose an applicant"} actions={
          <form className="row" onSubmit={(e) => { e.preventDefault(); go(input); }}>
            <input placeholder="Applicant id e.g. 100208" value={input} onChange={(e) => setInput(e.target.value)} style={{ width: 200 }} />
            <button className="btn sm" type="submit">Explore</button>
          </form>
        }>
          {!id && <p className="muted">Enter an applicant id, or pick one of the suspicious clusters on the right.</p>}
          {hood.loading && id && <Loading rows={2} />}
          {hood.error && <ErrorBox error={hood.error} />}
          {hood.data && (
            <>
              <div className="row" style={{ marginBottom: 8 }}>
                <Badge tone="info">{nodes.length} nodes</Badge><Badge tone="info">{hood.data.edges.length} edges</Badge>
                {counts.defaulted ? <Badge tone="bad">{counts.defaulted} defaulted</Badge> : null}
                {counts.repaid ? <Badge tone="good">{counts.repaid} repaid</Badge> : null}
              </div>
              <NeighbourhoodGraph nodes={nodes} edges={hood.data.edges} height={440} />
              <p className="small muted">Large node = selected applicant · medium = direct link · small = two hops away. Hover a node for its id.</p>
            </>
          )}
        </Card>
        <div className="stack">
          <Card title="Suspicious shared identifiers">
            {scen.loading && <Loading rows={1} />}
            {scen.data?.map((s) => (
              <button key={s.token} className={`btn ${pick === s.token ? "" : "ghost"} sm`} style={{ width: "100%", justifyContent: "space-between", marginBottom: 6 }}
                onClick={() => setPick(s.token)}>
                <span className="mono">{s.kind} …{s.token.slice(-6)}</span><span>{s.defaulted}/{s.members} defaulted</span>
              </button>
            ))}
            {pick && <p className="small muted">Score an applicant on this token in the Decision lab to see the GraphSAGE effect; to browse, enter any member id on the left.</p>}
          </Card>
          <Card title="Applicants in the live queue">
            <p className="small muted">Seeded back-test applicants are nodes in the training graph:</p>
            <div className="row">{seededIds.slice(0, 14).map((x) => <button key={x} className="btn ghost sm mono" onClick={() => { setInput(String(x)); go(String(x)); }}>{x}</button>)}</div>
          </Card>
        </div>
      </div>
    </>
  );
}
