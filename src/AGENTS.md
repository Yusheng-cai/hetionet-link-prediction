# Source Guidance

Modules under `src/hetionet_predictor/` own reusable logic. Keep files focused by responsibility:

- `data/`: loading, parsing, persistence
- `graph/`: graph construction and summaries
- `tasks/`: prediction tasks, splits, candidates, negatives
- `models/`: model interfaces and predictors
- `evaluation/`: metrics
- `reporting/`: report rendering

Model classes expose `fit` and `score` methods and return shared result dataclasses from `models/base.py`.
