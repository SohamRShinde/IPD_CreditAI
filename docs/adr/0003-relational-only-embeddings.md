# ADR 0003: GraphSAGE embeddings carry relational signal only

**Status:** accepted

## Context
A first version fed each applicant's own tabular features into the GraphSAGE self path. The supervised embedding then
re-encoded tabular risk the ensemble already had, and SHAP attributed most of every decision to "linked applicants",
even for applicants with no links at all. That explanation is wrong and could not be defended to a regulator.

## Decision
The self path receives only structural features (log link counts per edge type and a has-neighbours flag).
Neighbour messages carry neighbour features plus their known repayment outcome. Leakage is controlled with
training-only labels, the label trick and out-of-fold embeddings (see docs/ml-pipeline.md).

## Consequences
Graph-only validation AUC is modest (~0.58) because most applicants are isolated, but the ensemble's graph lift is
unchanged (+0.017 AUC). SHAP now ranks bureau scores first, and the R07 reason appears only when links exist.
Isolated applicants receive a constant embedding.
