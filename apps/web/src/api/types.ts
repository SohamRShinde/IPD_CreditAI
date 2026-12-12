export type DecisionCode = "APPROVE" | "REFER" | "DECLINE";

export interface User {
  id: number;
  email: string;
  name: string;
  role: "admin" | "underwriter" | "risk_analyst";
  permissions: string[];
  last_login_at: string | null;
}

export interface AppRow {
  id: number;
  ref: string;
  created_at: string;
  applicant_name: string;
  city: string;
  amount: number;
  term_months: number;
  status: DecisionCode;
  model_decision: DecisionCode;
  pd: number;
  score: number;
  grade: string;
  channel: string;
  expected_loss: number;
  reviewed: boolean;
}

export interface Contribution {
  group: string;
  code: string;
  label: string;
  value: number;
  features: { feature: string; label: string; value: number }[];
}

export interface Reason {
  code: string;
  group: string;
  impact: number;
  adverse: boolean;
  text: string;
}

export interface GraphSummary {
  method: string;
  neighbour_count: number;
  defaulted_neighbours: number;
  repaid_neighbours: number;
  by_type: Record<string, number>;
  neighbours: { applicant_id: number; via: string[]; outcome: "defaulted" | "repaid" | "unknown" }[];
  used_in_score: boolean;
}

export interface ScoreResult {
  model_version: string;
  graph_method: string;
  pd: number;
  pd_raw: number;
  components: Record<string, number>;
  score: number;
  grade: string;
  decision: DecisionCode;
  policy_rules: { rule: string; description: string; passed: boolean; effect: string }[];
  lgd: number;
  ead: number;
  expected_loss: number;
  interest_rate: number;
  emi: number;
  rate_breakdown: Record<string, number>;
  explanation: { base_value: number; output_value: number; contributions: Contribution[]; reasons: Reason[] };
  graph: GraphSummary;
  scorecard: { pd: number; score: number; points: { feature: string; bin: string; points: number; points_lost: number }[] };
  features: Record<string, number | null>;
  feature_labels: Record<string, string>;
  protected: { gender: string; age_band: string };
  latency_ms: number;
  bureau?: { bureaus_responded: number; thin_file: boolean };
}

export interface AppDetail extends AppRow {
  email_masked: string;
  phone_masked: string;
  pan_last4: string;
  purpose: string;
  income_annual: number;
  gender: string;
  age_band: string;
  actual_outcome: number | null;
  model_payload: Record<string, unknown>;
  decision: ScoreResult;
  reviews: { id: number; at: string; action: DecisionCode; note: string; reviewer: string; overrides_model: boolean }[];
  audit: { at: string; actor: string; action: string; details: Record<string, unknown> }[];
}

export interface RegistryRun {
  run_id: string;
  created_at: string;
  graph_method: string;
  auc: number;
  ks: number;
  gini: number;
  brier: number;
  psi: number;
  graph_lift: number;
  fairness_flagged: boolean;
  duration_s: number;
  status: string;
}

export interface Registry {
  production: string | null;
  runs: RegistryRun[];
  history?: { at: string; run_id: string; previous: string | null; by: string }[];
}

export interface StageState {
  key: string;
  name: string;
  description: string;
  status: "pending" | "running" | "done" | "failed";
  started_at: string | null;
  duration_s: number | null;
  logs: string[];
}

export interface StagesFile {
  run_id: string;
  status: string;
  started_at: string;
  finished_at: string | null;
  duration_s: number | null;
  meta: Record<string, unknown>;
  stages: StageState[];
  error?: string;
}

export interface ModelMetric {
  label: string;
  auc: number;
  gini: number;
  ks: number;
  average_precision: number;
  brier: number;
  log_loss: number;
  ece: number;
  mean_pd: number;
  observed_rate: number;
  n: number;
  auc_ci_low: number;
  auc_ci_high: number;
}

// The model report is large and loosely structured; pages narrow it locally.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Report = Record<string, any> & { run_id: string };
