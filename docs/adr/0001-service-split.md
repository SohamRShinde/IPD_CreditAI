# ADR 0001: Split the gateway from the ML service

**Status:** accepted

## Context
The paper describes a FastAPI endpoint and a Streamlit dashboard. A lending workflow also needs authentication,
an audit trail and a review queue, and its release cycle differs from the model's.

## Decision
Two Python services. The **gateway** owns users, applications, reviews, audit and monitoring, backed by a relational
database. The **ML service** owns training, the model registry and scoring, backed by run artefacts on disk. The
gateway is the only public backend and calls the ML service with a shared internal token. Streamlit is replaced
by a React console so the customer journey and back office share one codebase and design system.

## Consequences
Models can be retrained and promoted without redeploying the gateway; the ML service scales independently.
There is one more network hop (~1–2 ms locally) and a contract (`/v1/score`) to keep stable.
