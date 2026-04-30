# Hetionet Disease-Centered Link Prediction

This project explores disease-centered link prediction on Hetionet. It ranks candidate drugs and genes for a configurable panel of diseases using spectral graph methods, node2vec random-walk embeddings, and PyTorch Geometric GCN models.

## Workflow

1. Download or provide Hetionet v1.0.0 JSON data.
2. Parse and cache the graph.
3. Inspect global and disease-centered graph summaries.
4. Build leakage-safe target-edge splits.
5. Run spectral, node2vec, and GCN predictors.
6. Compare models and generate disease-centered reports.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,gcn]"
```

If PyTorch Geometric installation is not available on the machine, install `".[dev]"` and run the non-GCN tests and notebooks first.

## Commands

```bash
make test
make lint
make smoke
make notebooks
```

Large raw data, processed graph artifacts, generated results, and generated reports are ignored by git.
