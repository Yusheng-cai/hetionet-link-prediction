# Agent Guidance

This repository is a notebook-first research project for disease-centered link prediction on Hetionet.

## Rules

- Keep reusable logic in `src/hetionet_predictor/`.
- Keep notebooks readable and orchestration-focused.
- Do not commit downloaded Hetionet data, processed graph artifacts, generated reports, or result tables.
- Use `data/fixtures/` for tiny committed graphs used by tests.
- Preserve node type, relation type, edge direction, identifiers, and metadata when transforming graph data.
- Treat held-out target edges as unavailable before graph preprocessing, embeddings, walks, GCN training, and scoring.

## Commands

- Run tests: `make test`
- Run lint: `make lint`
- Run fixture smoke test: `make smoke`
- Regenerate notebook skeletons: `make notebooks`
