# ADR 0004: Train GraphSAGE in PyTorch, serve it in NumPy

**Status:** accepted

## Context
PyTorch adds roughly 700 MB to an image and cold-start time, and scoring needs only two small matrix products per
applicant.

## Decision
Export the trained weights, the first-layer message matrix and the first-layer hidden states of all graph nodes to
`sage.npz`. A new applicant is embedded inductively in NumPy from its neighbours' stored states. A unit test checks
the NumPy forward pass against a manual computation, and the pipeline embeds test rows exactly as new applicants.

## Consequences
The serving image has no torch dependency; the training image adds it (`INSTALL_TORCH=1`). Neighbours' stored states
do not include the new applicant until the next retrain, which is standard inductive behaviour.
