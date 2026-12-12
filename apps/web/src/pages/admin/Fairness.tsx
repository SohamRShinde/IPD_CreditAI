import { useState } from "react";
import type { Registry, Report } from "../../api/types";
import FairnessAttr, { type FairnessAttribute } from "../../components/FairnessAttr";
import { Card, ErrorBox, Loading, PageHeader, Seg } from "../../components/ui";
import { useApi } from "../../lib/useApi";

export default function Fairness() {
  const [source, setSource] = useState<"test" | "live">("test");
  const reg = useApi<Registry>("/admin/models");
  const prod = reg.data?.production;
  const rep = useApi<Report>(prod ? `/admin/models/${prod}` : null, { sections: "fairness" });
  const live = useApi<{ fairness: Record<string, FairnessAttribute> }>("/admin/monitoring", { days: 90 });
  const err = reg.error || rep.error || live.error;
  const attrs: Record<string, FairnessAttribute> | undefined =
    source === "test" ? rep.data?.fairness?.attributes : live.data?.fairness;
  const age = rep.data?.fairness?.attributes?.AGE_BAND as (FairnessAttribute & { groups: { group: string; default_rate?: number }[] }) | undefined;

  return (
    <>
      <PageHeader title="Fairness audit"
        sub="Run on every trained model and continuously on live decisions. Protected attributes are used only here, never as model inputs. A model is flagged when the Disparate Impact Ratio falls below 0.80 (four-fifths rule) or the Demographic Parity Difference exceeds 0.10."
        actions={<Seg options={[{ key: "test", label: "Held-out test set" }, { key: "live", label: "Live decisions (90d)" }]} value={source} onChange={setSource} />} />
      {err && <ErrorBox error={err} />}
      {!attrs && !err && <Loading rows={3} />}
      {attrs && <div className="grid g2" style={{ marginBottom: 16 }}>{Object.entries(attrs).map(([k, a]) => <FairnessAttr key={k} name={k} a={a} />)}</div>}
      {age && age.flagged && (
        <Card title="Reading the age-band flag">
          <p>
            The audit flags age band. The model does not use age band directly, but it uses age, employment tenure and bureau
            coverage, and younger applicants have thinner bureau files and higher observed default
            ({age.groups.map((g) => `${g.group}: ${g.default_rate != null ? (g.default_rate * 100).toFixed(1) + "%" : "—"}`).join(" · ")}).
          </p>
          <p className="muted" style={{ marginBottom: 0 }}>
            Approval-rate parity therefore conflicts with accurate risk ranking here. The equal-opportunity gap (approval among applicants
            who actually repaid) is the better diagnostic. Options to discuss with compliance: a separate thin-file policy with
            alternative data, a refer-not-decline rule for under-25s, or group-aware cut-offs where regulation allows.
            The flag goes to compliance and does not block deployment automatically.
          </p>
        </Card>
      )}
    </>
  );
}
