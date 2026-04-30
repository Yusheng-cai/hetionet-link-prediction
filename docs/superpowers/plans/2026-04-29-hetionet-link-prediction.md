# Hetionet Disease-Centered Link Prediction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a notebook-first Hetionet research pipeline that understands the graph, creates leakage-safe disease-centered link-prediction tasks, compares spectral, node2vec, and PyTorch Geometric GCN models, and generates disease reports.

**Architecture:** The notebooks orchestrate a reusable Python package under `src/hetionet_predictor/`. The package is split into data loading, graph summaries, task construction, model interfaces, evaluation, and reporting. Large data and generated outputs stay out of git; tiny fixtures make tests deterministic.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy, scikit-learn, networkx, PyYAML, matplotlib, Jinja2, gensim, PyTorch, PyTorch Geometric, pytest, Jupyter.

---

## Source Decisions

- Default Hetionet source: GitHub repository `https://github.com/hetio/hetionet`, file `hetnet/json/hetionet-v1.0.json.bz2`.
- Accepted raw formats for the first implementation: a GitHub clone with Git LFS files present, the downloaded bzip2-compressed JSON file, or the decompressed Hetionet JSON file.
- Fallback source: Zenodo record `10.5281/zenodo.268568`, file `dhimmel/hetionet-v1.0.0.zip`, for environments where GitHub LFS or raw-file download is unavailable.
- Preferred parser target: JSON, because the Hetionet repository documents JSON and Neo4j as the formats that preserve node and edge properties.
- Default target relations after Hetionet metadata inspection:
  - `CtD`: Compound treats Disease
  - `CpD`: Compound palliates Disease
  - `DaG`: Disease associates Gene
- Processed graph storage: compressed pickle for Python objects plus CSV exports for node and edge tables.
- GCN architecture: PyTorch Geometric `HeteroData` plus relation-specific `SAGEConv` layers and a dot-product decoder for target links.
- Report format: Markdown first, with CSV rankings alongside reports.
- Personalized PageRank: include as a graph-understanding and report-context metric, not as one of the three prediction model families.

## File Map

Create these files:

- `.gitignore`: ignore raw data, processed data, results, reports, local environments, and notebook checkpoints.
- `pyproject.toml`: package metadata, dependencies, pytest configuration.
- `README.md`: project overview, setup, and workflow.
- `Makefile`: common commands for test, lint, smoke, and notebook generation.
- `AGENTS.md`: root agent guidance.
- `src/AGENTS.md`: package boundary guidance.
- `notebooks/AGENTS.md`: notebook hygiene guidance.
- `data/AGENTS.md`: data handling guidance.
- `configs/AGENTS.md`: config guidance.
- `reports/AGENTS.md`: report output guidance.
- `docs/workflows/*.md`: short workflow guides.
- `scripts/create_notebooks.py`: placeholder in Task 1, replaced by reproducible notebook scaffolder in Task 11.
- `scripts/run_smoke.py`: placeholder in Task 1, replaced by end-to-end fixture smoke run in Task 12.
- `configs/default.yaml`: real-project disease panel, relations, model settings, split settings, output paths.
- `configs/fixture.yaml`: fixture disease panel for tests and smoke workflows.
- `data/fixtures/tiny_hetionet.json`: deterministic test graph.
- `src/hetionet_predictor/__init__.py`: package exports.
- `src/hetionet_predictor/config.py`: config dataclasses and YAML loading.
- `src/hetionet_predictor/data/schemas.py`: node, edge, and graph bundle dataclasses.
- `src/hetionet_predictor/data/hetionet_io.py`: download, extraction, JSON parsing, processed artifact storage.
- `src/hetionet_predictor/graph/build.py`: NetworkX and table construction.
- `src/hetionet_predictor/graph/understanding.py`: global and disease-centered graph summaries.
- `src/hetionet_predictor/tasks/splits.py`: target task construction, held-out splits, candidate pools, negative sampling.
- `src/hetionet_predictor/models/base.py`: shared model result dataclasses and interface.
- `src/hetionet_predictor/models/spectral.py`: spectral baseline.
- `src/hetionet_predictor/models/node2vec.py`: node2vec random-walk model.
- `src/hetionet_predictor/models/gcn.py`: PyTorch Geometric hetero GCN model.
- `src/hetionet_predictor/evaluation/metrics.py`: ranking and classification metrics.
- `src/hetionet_predictor/reporting/markdown.py`: Markdown and CSV report generation.
- `tests/*.py`: focused tests for each package layer.

Modify these files:

- `docs/superpowers/specs/2026-04-29-hetionet-link-prediction-design.md`: no required changes for this plan.

## Task 1: Project Scaffold, Agent Guidance, And Dependencies

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `Makefile`
- Create: `AGENTS.md`
- Create: `src/AGENTS.md`
- Create: `notebooks/AGENTS.md`
- Create: `data/AGENTS.md`
- Create: `configs/AGENTS.md`
- Create: `reports/AGENTS.md`
- Create: `docs/workflows/add-disease-panel.md`
- Create: `docs/workflows/change-target-relations.md`
- Create: `docs/workflows/run-graph-understanding.md`
- Create: `docs/workflows/add-prediction-model.md`
- Create: `docs/workflows/run-evaluation-and-reports.md`
- Create: `docs/workflows/debug-leakage.md`
- Create: `scripts/create_notebooks.py`
- Create: `scripts/run_smoke.py`
- Create: `src/hetionet_predictor/__init__.py`
- Test: `tests/test_imports.py`

- [ ] **Step 1: Write the failing import test**

Create `tests/test_imports.py`:

```python
def test_package_imports():
    import hetionet_predictor

    assert hetionet_predictor.__version__ == "0.1.0"
```

- [ ] **Step 2: Run the import test and verify it fails**

Run:

```bash
pytest tests/test_imports.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'hetionet_predictor'`.

- [ ] **Step 3: Create project metadata and package root**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "hetionet-predictor"
version = "0.1.0"
description = "Disease-centered link prediction on Hetionet"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "gensim>=4.3",
  "jinja2>=3.1",
  "matplotlib>=3.8",
  "networkx>=3.2",
  "numpy>=1.26",
  "pandas>=2.2",
  "pyyaml>=6.0",
  "scikit-learn>=1.4",
  "scipy>=1.11",
  "seaborn>=0.13",
  "tqdm>=4.66",
]

[project.optional-dependencies]
dev = [
  "ipykernel>=6.29",
  "jupyter>=1.0",
  "nbformat>=5.10",
  "pytest>=8.0",
  "ruff>=0.4",
]
gcn = [
  "torch>=2.3",
  "torch-geometric>=2.5",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
```

Create `src/hetionet_predictor/__init__.py`:

```python
"""Disease-centered link prediction tools for Hetionet."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Create git ignores and user-facing docs**

Create `.gitignore`:

```gitignore
.DS_Store
.ruff_cache/
.pytest_cache/
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/

data/raw/
data/processed/
results/
reports/*.md
reports/*.html
reports/*.csv
reports/*.parquet
reports/figures/
.superpowers/
```

Create `README.md`:

```markdown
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
```

Create `Makefile`:

```makefile
.PHONY: test lint smoke notebooks

test:
	pytest -v

lint:
	ruff check src tests scripts

smoke:
	python scripts/run_smoke.py

notebooks:
	python scripts/create_notebooks.py
```

Create `scripts/run_smoke.py`:

```python
"""Placeholder for the fixture smoke workflow added in Task 12."""


def main() -> None:
    print("Smoke workflow placeholder. Real fixture smoke run is added in Task 12.")


if __name__ == "__main__":
    main()
```

Create `scripts/create_notebooks.py`:

```python
"""Placeholder for notebook scaffolding added in Task 11."""


def main() -> None:
    print("Notebook scaffolder placeholder. Real notebook generation is added in Task 11.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Create AGENTS.md files**

Create `AGENTS.md`:

```markdown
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
```

Create `src/AGENTS.md`:

```markdown
# Source Guidance

Modules under `src/hetionet_predictor/` own reusable logic. Keep files focused by responsibility:

- `data/`: loading, parsing, persistence
- `graph/`: graph construction and summaries
- `tasks/`: prediction tasks, splits, candidates, negatives
- `models/`: model interfaces and predictors
- `evaluation/`: metrics
- `reporting/`: report rendering

Model classes expose `fit` and `score` methods and return shared result dataclasses from `models/base.py`.
```

Create `notebooks/AGENTS.md`:

```markdown
# Notebook Guidance

Notebooks narrate and inspect the workflow. They should call package functions instead of owning core logic. Keep random seeds explicit, write outputs under `results/` or `reports/`, and avoid committing bulky executed outputs.
```

Create `data/AGENTS.md`:

```markdown
# Data Guidance

- `data/raw/`: downloaded Hetionet archives and extracted raw files. Ignored by git.
- `data/processed/`: cached graph artifacts. Ignored by git.
- `data/fixtures/`: tiny deterministic graphs for tests. Committed.

Do not commit real Hetionet downloads or processed full-graph outputs.
```

Create `configs/AGENTS.md`:

```markdown
# Config Guidance

Configs define disease panels, target relations, split settings, model settings, and output paths. Keep defaults reproducible and document relation direction clearly.
```

Create `reports/AGENTS.md`:

```markdown
# Report Guidance

Generated reports describe candidates as unrepresented in the configured Hetionet snapshot, not biologically novel. Reports should include the config path, data source, graph snapshot, model parameters, and run timestamp.
```

- [ ] **Step 6: Create workflow docs**

Create `docs/workflows/add-disease-panel.md`:

```markdown
# Add A Disease Panel

Edit `configs/default.yaml` or create a new config. Add disease node identifiers under `disease_panel`. Use Hetionet node identifiers, not display names, when possible. Run `pytest tests/test_config.py -v` after changing defaults.
```

Create `docs/workflows/change-target-relations.md`:

```markdown
# Change Target Relations

Edit `target_relations` in the config. Each relation must define `name`, `kind`, `candidate_type`, and `direction`. Use `candidate_to_disease` for edges like `CtD` and `CpD`; use `disease_to_candidate` for edges like `DaG`.
```

Create `docs/workflows/run-graph-understanding.md`:

```markdown
# Run Graph Understanding

Run notebook `01_graph_understanding.ipynb` after parsing Hetionet. Inspect node counts, edge counts, degree summaries, PageRank hubs, connected components, and disease neighborhoods before running prediction models.
```

Create `docs/workflows/add-prediction-model.md`:

```markdown
# Add A Prediction Model

Create a model module under `src/hetionet_predictor/models/`. Return `PredictionTable` objects from `models/base.py`. Add tests using `data/fixtures/tiny_hetionet.json`. Verify held-out edges are absent from training graph inputs.
```

Create `docs/workflows/run-evaluation-and-reports.md`:

```markdown
# Run Evaluation And Reports

Run notebooks `02_define_tasks_and_splits.ipynb` through `06_compare_models_and_generate_reports.ipynb`. Review Hits@K, MRR, AUROC, AUPRC, model agreement, and disease-specific candidate tables.
```

Create `docs/workflows/debug-leakage.md`:

```markdown
# Debug Leakage

For any held-out target edge, confirm the edge identifier is absent from the training `GraphBundle` before fitting spectral embeddings, node2vec walks, and GCN batches. Run `pytest tests/test_splits.py -v` after editing split logic.
```

- [ ] **Step 7: Run the import test and verify it passes**

Run:

```bash
pytest tests/test_imports.py -v
make smoke
make notebooks
```

Expected: import test passes, and both placeholder commands print planned-later messages and exit successfully.

- [ ] **Step 8: Commit scaffold**

Run:

```bash
git add .gitignore pyproject.toml README.md Makefile AGENTS.md src/AGENTS.md notebooks/AGENTS.md data/AGENTS.md configs/AGENTS.md reports/AGENTS.md docs/workflows scripts src/hetionet_predictor/__init__.py tests/test_imports.py
git commit -m "chore: scaffold Hetionet prediction project"
```

## Task 2: Hetionet Schemas, Fixture Graph, Parser, And NetworkX Builder

**Files:**
- Create: `data/fixtures/tiny_hetionet.json`
- Create: `src/hetionet_predictor/data/__init__.py`
- Create: `src/hetionet_predictor/data/schemas.py`
- Create: `src/hetionet_predictor/data/hetionet_io.py`
- Create: `src/hetionet_predictor/graph/__init__.py`
- Create: `src/hetionet_predictor/graph/build.py`
- Test: `tests/test_hetionet_io.py`
- Test: `tests/test_graph_build.py`

- [ ] **Step 1: Write parser and builder tests**

Create `tests/test_hetionet_io.py`:

```python
from pathlib import Path

import pytest

from hetionet_predictor.data.hetionet_io import load_hetionet_json


FIXTURE = Path("data/fixtures/tiny_hetionet.json")


def test_load_hetionet_json_preserves_types_and_properties():
    bundle = load_hetionet_json(FIXTURE)

    assert len(bundle.nodes) == 9
    assert len(bundle.edges) == 10
    assert bundle.node_by_id["Disease::D1"].kind == "Disease"
    assert bundle.edge_by_id[0].kind == "CtD"
    assert bundle.edge_by_id[0].properties["source"] == "fixture"


def test_load_hetionet_json_rejects_missing_file():
    with pytest.raises(FileNotFoundError, match="Hetionet JSON not found"):
        load_hetionet_json(Path("data/fixtures/missing.json"))
```

Create `tests/test_graph_build.py`:

```python
from pathlib import Path

from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.graph.build import build_multidigraph, node_table, edge_table


def test_build_multidigraph_has_metadata():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    graph = build_multidigraph(bundle)

    assert graph.number_of_nodes() == 9
    assert graph.number_of_edges() == 10
    assert graph.nodes["Disease::D1"]["kind"] == "Disease"


def test_node_and_edge_tables_are_typed():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))

    nodes = node_table(bundle)
    edges = edge_table(bundle)

    assert set(nodes.columns) == {"id", "name", "kind"}
    assert {"edge_id", "source", "target", "kind", "direction"}.issubset(edges.columns)
    assert nodes.loc[nodes["id"] == "Gene::G1", "kind"].item() == "Gene"
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
pytest tests/test_hetionet_io.py tests/test_graph_build.py -v
```

Expected: FAIL because `hetionet_predictor.data` does not exist.

- [ ] **Step 3: Create the tiny fixture graph**

Create `data/fixtures/tiny_hetionet.json`:

```json
{
  "metadata": {
    "name": "tiny_hetionet",
    "version": "fixture"
  },
  "nodes": [
    {"identifier": "Disease::D1", "name": "Disease One", "kind": "Disease", "data": {"doid": "D1"}},
    {"identifier": "Disease::D2", "name": "Disease Two", "kind": "Disease", "data": {"doid": "D2"}},
    {"identifier": "Compound::C1", "name": "Compound One", "kind": "Compound", "data": {"drugbank": "C1"}},
    {"identifier": "Compound::C2", "name": "Compound Two", "kind": "Compound", "data": {"drugbank": "C2"}},
    {"identifier": "Compound::C3", "name": "Compound Three", "kind": "Compound", "data": {"drugbank": "C3"}},
    {"identifier": "Gene::G1", "name": "Gene One", "kind": "Gene", "data": {"entrez": "G1"}},
    {"identifier": "Gene::G2", "name": "Gene Two", "kind": "Gene", "data": {"entrez": "G2"}},
    {"identifier": "Pathway::P1", "name": "Pathway One", "kind": "Pathway", "data": {}},
    {"identifier": "Symptom::S1", "name": "Symptom One", "kind": "Symptom", "data": {}}
  ],
  "edges": [
    {"source_id": "Compound::C1", "target_id": "Disease::D1", "kind": "CtD", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Compound::C2", "target_id": "Disease::D1", "kind": "CpD", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Compound::C2", "target_id": "Disease::D2", "kind": "CtD", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Disease::D1", "target_id": "Gene::G1", "kind": "DaG", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Disease::D1", "target_id": "Gene::G2", "kind": "DaG", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Disease::D2", "target_id": "Gene::G2", "kind": "DaG", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Gene::G1", "target_id": "Pathway::P1", "kind": "GpPW", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Gene::G2", "target_id": "Pathway::P1", "kind": "GpPW", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Disease::D1", "target_id": "Symptom::S1", "kind": "DpS", "direction": "forward", "data": {"source": "fixture"}},
    {"source_id": "Compound::C3", "target_id": "Gene::G1", "kind": "CbG", "direction": "forward", "data": {"source": "fixture"}}
  ]
}
```

- [ ] **Step 4: Implement schemas and parser**

Create `src/hetionet_predictor/data/__init__.py`:

```python
"""Data loading and schema helpers."""
```

Create `src/hetionet_predictor/data/schemas.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NodeRecord:
    id: str
    name: str
    kind: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class EdgeRecord:
    edge_id: int
    source: str
    target: str
    kind: str
    direction: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class GraphBundle:
    nodes: tuple[NodeRecord, ...]
    edges: tuple[EdgeRecord, ...]
    metadata: dict[str, Any]

    @property
    def node_by_id(self) -> dict[str, NodeRecord]:
        return {node.id: node for node in self.nodes}

    @property
    def edge_by_id(self) -> dict[int, EdgeRecord]:
        return {edge.edge_id: edge for edge in self.edges}

    def without_edges(self, edge_ids: set[int]) -> "GraphBundle":
        kept_edges = tuple(edge for edge in self.edges if edge.edge_id not in edge_ids)
        metadata = dict(self.metadata)
        metadata["removed_edge_ids"] = sorted(edge_ids)
        return GraphBundle(nodes=self.nodes, edges=kept_edges, metadata=metadata)
```

Create `src/hetionet_predictor/data/hetionet_io.py`:

```python
from __future__ import annotations

import bz2
import json
import pickle
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from hetionet_predictor.data.schemas import EdgeRecord, GraphBundle, NodeRecord

GITHUB_JSON_BZ2_URL = "https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2"
ZENODO_ZIP_URL = "https://zenodo.org/records/268568/files/dhimmel%2Fhetionet-v1.0.0.zip?download=1"


def download_hetionet_json_bz2(destination: Path, url: str = GITHUB_JSON_BZ2_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    urlretrieve(url, destination)
    return destination


def decompress_bz2_json(source_path: Path, destination_path: Path) -> Path:
    if not source_path.exists():
        raise FileNotFoundError(f"Hetionet JSON bzip2 file not found: {source_path}")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(source_path, "rb") as source, destination_path.open("wb") as destination:
        destination.write(source.read())
    return destination_path


def extract_first_json_from_zenodo_zip(zip_path: Path, destination_dir: Path) -> Path:
    if not zip_path.exists():
        raise FileNotFoundError(f"Hetionet zip not found: {zip_path}")
    destination_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        json_members = [name for name in archive.namelist() if name.endswith(".json")]
        if not json_members:
            raise ValueError(f"No JSON files found in Hetionet archive: {zip_path}")
        member = sorted(json_members)[0]
        archive.extract(member, destination_dir)
    return destination_dir / member


def load_hetionet_json(path: Path) -> GraphBundle:
    if not path.exists():
        raise FileNotFoundError(f"Hetionet JSON not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    nodes = tuple(_parse_node(index, item) for index, item in enumerate(raw.get("nodes", [])))
    node_ids = {node.id for node in nodes}
    edges = tuple(_parse_edge(index, item, node_ids) for index, item in enumerate(raw.get("edges", [])))
    metadata = dict(raw.get("metadata", {}))
    metadata.setdefault("source_path", str(path))
    return GraphBundle(nodes=nodes, edges=edges, metadata=metadata)


def save_processed_bundle(bundle: GraphBundle, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)
    return path


def load_processed_bundle(path: Path) -> GraphBundle:
    if not path.exists():
        raise FileNotFoundError(f"Processed graph bundle not found: {path}")
    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, GraphBundle):
        raise TypeError(f"Processed artifact is not a GraphBundle: {path}")
    return loaded


def _parse_node(index: int, item: dict) -> NodeRecord:
    kind = str(item.get("kind") or item.get("label") or item.get("type") or "Unknown")
    identifier = _normalize_node_id(kind, item.get("identifier") or item.get("id") or item.get("identifier_id") or index)
    name = str(item.get("name") or identifier)
    properties = dict(item.get("data") or item.get("properties") or {})
    return NodeRecord(id=identifier, name=name, kind=kind, properties=properties)


def _parse_edge(index: int, item: dict, node_ids: set[str]) -> EdgeRecord:
    source = _normalize_endpoint_id(item.get("source_id") or item.get("source") or item.get("source_identifier"))
    target = _normalize_endpoint_id(item.get("target_id") or item.get("target") or item.get("target_identifier"))
    if source not in node_ids:
        raise ValueError(f"Edge {index} has unknown source node: {source}")
    if target not in node_ids:
        raise ValueError(f"Edge {index} has unknown target node: {target}")
    kind = str(item.get("kind") or item.get("type") or item.get("metaedge") or "Unknown")
    direction = str(item.get("direction") or "forward")
    properties = dict(item.get("data") or item.get("properties") or {})
    return EdgeRecord(
        edge_id=index,
        source=source,
        target=target,
        kind=kind,
        direction=direction,
        properties=properties,
    )


def _normalize_node_id(kind: str, identifier: object) -> str:
    identifier_text = str(identifier)
    if "::" in identifier_text:
        return identifier_text
    return f"{kind}::{identifier_text}"


def _normalize_endpoint_id(value: object) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return _normalize_node_id(str(value[0]), value[1])
    return str(value)
```

- [ ] **Step 5: Implement graph builders**

Create `src/hetionet_predictor/graph/__init__.py`:

```python
"""Graph construction and graph understanding helpers."""
```

Create `src/hetionet_predictor/graph/build.py`:

```python
from __future__ import annotations

import networkx as nx
import pandas as pd

from hetionet_predictor.data.schemas import GraphBundle


def build_multidigraph(bundle: GraphBundle) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(name=bundle.metadata.get("name", "hetionet"))
    for node in bundle.nodes:
        graph.add_node(node.id, name=node.name, kind=node.kind, **node.properties)
    for edge in bundle.edges:
        graph.add_edge(
            edge.source,
            edge.target,
            key=edge.edge_id,
            edge_id=edge.edge_id,
            kind=edge.kind,
            direction=edge.direction,
            **edge.properties,
        )
    return graph


def build_simple_projection(bundle: GraphBundle) -> nx.Graph:
    graph = nx.Graph(name=f"{bundle.metadata.get('name', 'hetionet')}_projection")
    for node in bundle.nodes:
        graph.add_node(node.id, name=node.name, kind=node.kind)
    for edge in bundle.edges:
        graph.add_edge(edge.source, edge.target)
    return graph


def node_table(bundle: GraphBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [{"id": node.id, "name": node.name, "kind": node.kind} for node in bundle.nodes],
        columns=["id", "name", "kind"],
    )


def edge_table(bundle: GraphBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "edge_id": edge.edge_id,
                "source": edge.source,
                "target": edge.target,
                "kind": edge.kind,
                "direction": edge.direction,
            }
            for edge in bundle.edges
        ],
        columns=["edge_id", "source", "target", "kind", "direction"],
    )
```

- [ ] **Step 6: Run parser and graph tests**

Run:

```bash
pytest tests/test_hetionet_io.py tests/test_graph_build.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit data loading and graph builder**

Run:

```bash
git add data/fixtures src/hetionet_predictor/data src/hetionet_predictor/graph tests/test_hetionet_io.py tests/test_graph_build.py
git commit -m "feat: parse Hetionet graph fixtures"
```

## Task 3: Configuration And Target Relation Resolution

**Files:**
- Create: `configs/default.yaml`
- Create: `configs/fixture.yaml`
- Create: `src/hetionet_predictor/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write config tests**

Create `tests/test_config.py`:

```python
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config


def _valid_config_text(direction: str = "candidate_to_disease") -> str:
    return f"""
random_seed: 13
data:
  raw_dir: data/raw
  processed_dir: data/processed
  github_json_bz2: data/raw/hetionet-v1.0.json.bz2
  extracted_json: data/raw/hetionet-v1.0.0.json
  processed_bundle: data/processed/hetionet-v1.0.0.bundle.pkl
disease_panel: ["Disease::D1"]
target_relations:
  - name: compound_treats_disease
    kind: CtD
    candidate_type: Compound
    direction: {direction}
splits:
  validation_fraction: 0.2
  test_fraction: 0.2
  minimum_edges_per_disease_relation: 1
  negatives_per_positive: 5
models: {{}}
outputs: {{}}
"""


def test_load_default_config():
    config = load_config(Path("configs/default.yaml"))

    assert config.random_seed == 13
    assert "Disease::DOID:0050156" in config.disease_panel
    assert "Disease::DOID:2377" in config.disease_panel
    assert "Disease::D1" not in config.disease_panel
    assert config.target_relations[0].kind == "CtD"
    assert config.target_relations[0].direction == "candidate_to_disease"


def test_load_fixture_config():
    config = load_config(Path("configs/fixture.yaml"))

    assert "Disease::D1" in config.disease_panel
    assert "Disease::D2" in config.disease_panel
    assert config.target_relations[0].kind == "CtD"


def test_config_rejects_invalid_relation_direction(tmp_path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(_valid_config_text(direction="sideways"), encoding="utf-8")

    with pytest.raises(ValueError, match="direction must be one of"):
        load_config(config_path)


def test_config_rejects_empty_yaml_with_path_context(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"Invalid config {config_path}: empty"):
        load_config(config_path)
```

- [ ] **Step 2: Run config tests and verify they fail**

Run:

```bash
pytest tests/test_config.py -v
```

Expected: FAIL because `hetionet_predictor.config` does not exist.

- [ ] **Step 3: Create default config**

Create `configs/default.yaml`:

```yaml
random_seed: 13

data:
  raw_dir: data/raw
  processed_dir: data/processed
  github_json_bz2: data/raw/hetionet-v1.0.json.bz2
  extracted_json: data/raw/hetionet-v1.0.0.json
  processed_bundle: data/processed/hetionet-v1.0.0.bundle.pkl

disease_panel:
  - Disease::DOID:0050156 # idiopathic pulmonary fibrosis
  - Disease::DOID:2377 # multiple sclerosis
  - Disease::DOID:14330 # Parkinson's disease
  - Disease::DOID:9351 # diabetes mellitus
  - Disease::DOID:8398 # osteoarthritis

target_relations:
  - name: compound_treats_disease
    kind: CtD
    candidate_type: Compound
    direction: candidate_to_disease
  - name: compound_palliates_disease
    kind: CpD
    candidate_type: Compound
    direction: candidate_to_disease
  - name: disease_associates_gene
    kind: DaG
    candidate_type: Gene
    direction: disease_to_candidate

splits:
  validation_fraction: 0.2
  test_fraction: 0.2
  minimum_edges_per_disease_relation: 1
  negatives_per_positive: 5

models:
  spectral:
    dimensions: 16
  node2vec:
    dimensions: 16
    walk_length: 10
    walks_per_node: 5
    window: 5
    p: 1.0
    q: 1.0
    epochs: 5
  gcn:
    hidden_channels: 32
    epochs: 25
    learning_rate: 0.01
    device: auto

outputs:
  results_dir: results
  reports_dir: reports
```

Create `configs/fixture.yaml` with the same shape as `configs/default.yaml`, but with:

```yaml
disease_panel:
  - Disease::D1
  - Disease::D2
```

- [ ] **Step 4: Implement config loader**

Create `src/hetionet_predictor/config.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_DIRECTIONS = {"candidate_to_disease", "disease_to_candidate"}


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    github_json_bz2: Path
    extracted_json: Path
    processed_bundle: Path


@dataclass(frozen=True)
class TargetRelationConfig:
    name: str
    kind: str
    candidate_type: str
    direction: str

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            valid = ", ".join(sorted(VALID_DIRECTIONS))
            raise ValueError(f"direction must be one of: {valid}")


@dataclass(frozen=True)
class SplitConfig:
    validation_fraction: float
    test_fraction: float
    minimum_edges_per_disease_relation: int
    negatives_per_positive: int


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int
    data: DataConfig
    disease_panel: tuple[str, ...]
    target_relations: tuple[TargetRelationConfig, ...]
    splits: SplitConfig
    models: dict[str, Any]
    outputs: dict[str, Any]


def load_config(path: Path) -> ProjectConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise _invalid(path, f"YAML parse error: {exc}") from exc

    raw = _require_mapping(path, loaded, "root")
    data = _require_mapping(path, _required(path, raw, "data"), "data")
    splits = _require_mapping(path, _required(path, raw, "splits"), "splits")
    target_relation_items = _require_sequence(
        path,
        _required(path, raw, "target_relations"),
        "target_relations",
    )
    target_relations = tuple(
        _parse_target_relation(path, index, item)
        for index, item in enumerate(target_relation_items)
    )
    return ProjectConfig(
        random_seed=_as_int(path, "random_seed", _required(path, raw, "random_seed")),
        data=DataConfig(
            raw_dir=Path(str(_required(path, data, "data.raw_dir"))),
            processed_dir=Path(str(_required(path, data, "data.processed_dir"))),
            github_json_bz2=Path(str(_required(path, data, "data.github_json_bz2"))),
            extracted_json=Path(str(_required(path, data, "data.extracted_json"))),
            processed_bundle=Path(str(_required(path, data, "data.processed_bundle"))),
        ),
        disease_panel=tuple(
            str(item)
            for item in _require_sequence(
                path,
                _required(path, raw, "disease_panel"),
                "disease_panel",
            )
        ),
        target_relations=target_relations,
        splits=SplitConfig(
            validation_fraction=_as_float(
                path,
                "splits.validation_fraction",
                _required(path, splits, "splits.validation_fraction"),
            ),
            test_fraction=_as_float(
                path,
                "splits.test_fraction",
                _required(path, splits, "splits.test_fraction"),
            ),
            minimum_edges_per_disease_relation=_as_int(
                path,
                "splits.minimum_edges_per_disease_relation",
                _required(path, splits, "splits.minimum_edges_per_disease_relation"),
            ),
            negatives_per_positive=_as_int(
                path,
                "splits.negatives_per_positive",
                _required(path, splits, "splits.negatives_per_positive"),
            ),
        ),
        models=dict(_require_mapping(path, _required(path, raw, "models"), "models")),
        outputs=dict(_require_mapping(path, _required(path, raw, "outputs"), "outputs")),
    )


def _parse_target_relation(
    path: Path,
    index: int,
    item: object,
) -> TargetRelationConfig:
    field = f"target_relations[{index}]"
    relation = _require_mapping(path, item, field)
    name = str(_required(path, relation, f"{field}.name"))
    kind = str(_required(path, relation, f"{field}.kind"))
    candidate_type = str(_required(path, relation, f"{field}.candidate_type"))
    direction = str(_required(path, relation, f"{field}.direction"))
    try:
        return TargetRelationConfig(
            name=name,
            kind=kind,
            candidate_type=candidate_type,
            direction=direction,
        )
    except ValueError as exc:
        raise _invalid(path, f"{field}.direction {exc}") from exc


def _required(path: Path, mapping: dict[str, Any], field: str) -> Any:
    key = field.rsplit(".", maxsplit=1)[-1]
    if key not in mapping:
        raise _invalid(path, f"missing required field {field}")
    return mapping[key]


def _require_mapping(path: Path, value: object, field: str) -> dict[str, Any]:
    if value is None:
        raise _invalid(path, "empty YAML" if field == "root" else f"{field} must be a mapping")
    if not isinstance(value, dict):
        raise _invalid(path, f"{field} must be a mapping")
    return value


def _require_sequence(path: Path, value: object, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise _invalid(path, f"{field} must be a list")
    return value


def _as_int(path: Path, field: str, value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(path, f"{field} must be an integer") from exc


def _as_float(path: Path, field: str, value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(path, f"{field} must be a number") from exc


def _invalid(path: Path, message: str) -> ValueError:
    return ValueError(f"Invalid config {path}: {message}")
```

- [ ] **Step 5: Run config tests**

Run:

```bash
pytest tests/test_config.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit configuration**

Run:

```bash
git add configs/default.yaml configs/fixture.yaml src/hetionet_predictor/config.py tests/test_config.py
git commit -m "feat: add experiment configuration"
```

## Task 4: Graph Understanding Summaries

**Files:**
- Create: `src/hetionet_predictor/graph/understanding.py`
- Test: `tests/test_graph_understanding.py`

- [ ] **Step 1: Write graph-understanding tests**

Create `tests/test_graph_understanding.py`:

```python
from pathlib import Path

from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.graph.understanding import disease_neighborhood_summary, global_summary


def test_global_summary_counts_types_and_hubs():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    summary = global_summary(bundle)

    assert summary.node_counts_by_type["Disease"] == 2
    assert summary.edge_counts_by_kind["DaG"] == 3
    assert summary.connected_components == 1
    assert summary.top_degree_nodes[0].node_id == "Disease::D1"


def test_disease_neighborhood_summary_reports_known_neighbors():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    summary = disease_neighborhood_summary(bundle, "Disease::D1", hop_limit=1)

    assert summary.disease_id == "Disease::D1"
    assert summary.neighbor_counts_by_type["Compound"] == 2
    assert summary.relation_counts["DaG"] == 2
```

- [ ] **Step 2: Run graph-understanding tests and verify they fail**

Run:

```bash
pytest tests/test_graph_understanding.py -v
```

Expected: FAIL because `graph.understanding` does not exist.

- [ ] **Step 3: Implement graph summaries**

Create `src/hetionet_predictor/graph/understanding.py`:

```python
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import networkx as nx

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.graph.build import build_simple_projection


@dataclass(frozen=True)
class NodeScore:
    node_id: str
    kind: str
    score: float


@dataclass(frozen=True)
class GlobalGraphSummary:
    node_counts_by_type: dict[str, int]
    edge_counts_by_kind: dict[str, int]
    connected_components: int
    top_degree_nodes: list[NodeScore]
    top_pagerank_nodes: list[NodeScore]


@dataclass(frozen=True)
class DiseaseNeighborhoodSummary:
    disease_id: str
    hop_limit: int
    neighbor_counts_by_type: dict[str, int]
    relation_counts: dict[str, int]
    neighbor_ids: list[str]


def global_summary(bundle: GraphBundle, top_n: int = 10) -> GlobalGraphSummary:
    node_counts = Counter(node.kind for node in bundle.nodes)
    edge_counts = Counter(edge.kind for edge in bundle.edges)
    graph = build_simple_projection(bundle)
    node_by_id = bundle.node_by_id
    degree_scores = sorted(graph.degree, key=lambda item: (-item[1], item[0]))[:top_n]
    pagerank = nx.pagerank(graph) if graph.number_of_nodes() else {}
    pagerank_scores = sorted(pagerank.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    return GlobalGraphSummary(
        node_counts_by_type=dict(node_counts),
        edge_counts_by_kind=dict(edge_counts),
        connected_components=nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        top_degree_nodes=[
            NodeScore(node_id=node_id, kind=node_by_id[node_id].kind, score=float(score))
            for node_id, score in degree_scores
        ],
        top_pagerank_nodes=[
            NodeScore(node_id=node_id, kind=node_by_id[node_id].kind, score=float(score))
            for node_id, score in pagerank_scores
        ],
    )


def disease_neighborhood_summary(
    bundle: GraphBundle,
    disease_id: str,
    hop_limit: int = 1,
) -> DiseaseNeighborhoodSummary:
    if disease_id not in bundle.node_by_id:
        raise KeyError(f"Disease node not found: {disease_id}")
    graph = build_simple_projection(bundle)
    visited = {disease_id}
    queue: deque[tuple[str, int]] = deque([(disease_id, 0)])
    while queue:
        node_id, depth = queue.popleft()
        if depth == hop_limit:
            continue
        for neighbor_id in graph.neighbors(node_id):
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                queue.append((neighbor_id, depth + 1))

    neighbor_ids = sorted(visited - {disease_id})
    node_by_id = bundle.node_by_id
    neighbor_counts = Counter(node_by_id[node_id].kind for node_id in neighbor_ids)
    relation_counts = Counter(
        edge.kind
        for edge in bundle.edges
        if edge.source == disease_id
        or edge.target == disease_id
        or edge.source in neighbor_ids
        and edge.target in neighbor_ids
    )
    return DiseaseNeighborhoodSummary(
        disease_id=disease_id,
        hop_limit=hop_limit,
        neighbor_counts_by_type=dict(neighbor_counts),
        relation_counts=dict(relation_counts),
        neighbor_ids=neighbor_ids,
    )
```

- [ ] **Step 4: Run graph-understanding tests**

Run:

```bash
pytest tests/test_graph_understanding.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit graph understanding**

Run:

```bash
git add src/hetionet_predictor/graph/understanding.py tests/test_graph_understanding.py
git commit -m "feat: summarize Hetionet graph structure"
```

## Task 5: Leakage-Safe Prediction Tasks, Splits, Candidates, And Negatives

**Files:**
- Create: `src/hetionet_predictor/tasks/__init__.py`
- Create: `src/hetionet_predictor/tasks/splits.py`
- Test: `tests/test_splits.py`

- [ ] **Step 1: Write split tests**

Create `tests/test_splits.py`:

```python
from pathlib import Path

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges


def test_build_prediction_tasks_resolves_positive_edges():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))

    tasks = build_prediction_tasks(bundle, config)

    task_names = {task.name for task in tasks}
    assert "compound_treats_disease:Disease::D1" in task_names
    d1_ctd = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")
    assert d1_ctd.positive_edge_ids == {0}
    assert "Compound::C3" in d1_ctd.candidate_ids


def test_split_target_edges_removes_held_out_edges_from_training_graph():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)

    split = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=1.0, seed=13)

    held_out = set(split.test_edge_ids)
    training_edge_ids = {edge.edge_id for edge in split.training_bundle.edges}
    assert held_out
    assert held_out.isdisjoint(training_edge_ids)
```

- [ ] **Step 2: Run split tests and verify they fail**

Run:

```bash
pytest tests/test_splits.py -v
```

Expected: FAIL because `hetionet_predictor.tasks` does not exist.

- [ ] **Step 3: Implement prediction tasks and splits**

Create `src/hetionet_predictor/tasks/__init__.py`:

```python
"""Prediction task construction and leakage-safe splits."""
```

Create `src/hetionet_predictor/tasks/splits.py`:

```python
from __future__ import annotations

import random
from dataclasses import dataclass

from hetionet_predictor.config import ProjectConfig, TargetRelationConfig
from hetionet_predictor.data.schemas import EdgeRecord, GraphBundle


@dataclass(frozen=True)
class PredictionTask:
    name: str
    disease_id: str
    relation: TargetRelationConfig
    positive_edge_ids: set[int]
    candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class SplitBundle:
    training_bundle: GraphBundle
    validation_edge_ids: tuple[int, ...]
    test_edge_ids: tuple[int, ...]


def build_prediction_tasks(bundle: GraphBundle, config: ProjectConfig) -> tuple[PredictionTask, ...]:
    tasks: list[PredictionTask] = []
    for disease_id in config.disease_panel:
        if disease_id not in bundle.node_by_id:
            raise KeyError(f"Configured disease not found in graph: {disease_id}")
        for relation in config.target_relations:
            positives = {
                edge.edge_id
                for edge in bundle.edges
                if _edge_matches_disease_relation(edge, disease_id, relation)
            }
            candidates = tuple(
                sorted(
                    node.id
                    for node in bundle.nodes
                    if node.kind == relation.candidate_type and node.id != disease_id
                )
            )
            tasks.append(
                PredictionTask(
                    name=f"{relation.name}:{disease_id}",
                    disease_id=disease_id,
                    relation=relation,
                    positive_edge_ids=positives,
                    candidate_ids=candidates,
                )
            )
    return tuple(tasks)


def split_target_edges(
    bundle: GraphBundle,
    tasks: tuple[PredictionTask, ...],
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> SplitBundle:
    rng = random.Random(seed)
    validation_ids: set[int] = set()
    test_ids: set[int] = set()
    for task in tasks:
        edge_ids = sorted(task.positive_edge_ids)
        rng.shuffle(edge_ids)
        validation_count = int(len(edge_ids) * validation_fraction)
        test_count = int(len(edge_ids) * test_fraction)
        validation_ids.update(edge_ids[:validation_count])
        test_ids.update(edge_ids[validation_count : validation_count + test_count])
    removed = validation_ids | test_ids
    return SplitBundle(
        training_bundle=bundle.without_edges(removed),
        validation_edge_ids=tuple(sorted(validation_ids)),
        test_edge_ids=tuple(sorted(test_ids)),
    )


def negative_pairs_for_task(
    bundle: GraphBundle,
    task: PredictionTask,
    count: int,
    seed: int,
) -> tuple[tuple[str, str], ...]:
    rng = random.Random(seed)
    existing_pairs = {_edge_pair_for_relation(edge, task.relation) for edge in bundle.edges}
    disease_id = task.disease_id
    negatives: list[tuple[str, str]] = []
    candidates = list(task.candidate_ids)
    rng.shuffle(candidates)
    for candidate_id in candidates:
        pair = _candidate_disease_pair(candidate_id, disease_id, task.relation)
        if pair not in existing_pairs:
            negatives.append(pair)
        if len(negatives) == count:
            break
    if len(negatives) < count:
        raise ValueError(f"Not enough negative candidates for task: {task.name}")
    return tuple(negatives)


def candidate_pair(candidate_id: str, disease_id: str, relation: TargetRelationConfig) -> tuple[str, str]:
    return _candidate_disease_pair(candidate_id, disease_id, relation)


def _edge_matches_disease_relation(
    edge: EdgeRecord,
    disease_id: str,
    relation: TargetRelationConfig,
) -> bool:
    if edge.kind != relation.kind:
        return False
    if relation.direction == "candidate_to_disease":
        return edge.target == disease_id
    if relation.direction == "disease_to_candidate":
        return edge.source == disease_id
    raise ValueError(f"Unsupported relation direction: {relation.direction}")


def _edge_pair_for_relation(edge: EdgeRecord, relation: TargetRelationConfig) -> tuple[str, str]:
    if relation.direction == "candidate_to_disease":
        return (edge.source, edge.target)
    if relation.direction == "disease_to_candidate":
        return (edge.target, edge.source)
    raise ValueError(f"Unsupported relation direction: {relation.direction}")


def _candidate_disease_pair(
    candidate_id: str,
    disease_id: str,
    relation: TargetRelationConfig,
) -> tuple[str, str]:
    if relation.direction == "candidate_to_disease":
        return (candidate_id, disease_id)
    if relation.direction == "disease_to_candidate":
        return (candidate_id, disease_id)
    raise ValueError(f"Unsupported relation direction: {relation.direction}")
```

- [ ] **Step 4: Run split tests**

Run:

```bash
pytest tests/test_splits.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit task construction and splits**

Run:

```bash
git add src/hetionet_predictor/tasks tests/test_splits.py
git commit -m "feat: build leakage-safe prediction tasks"
```

## Task 6: Evaluation Metrics And Ranking Tables

**Files:**
- Create: `src/hetionet_predictor/evaluation/__init__.py`
- Create: `src/hetionet_predictor/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write metric tests**

Create `tests/test_metrics.py`:

```python
import pandas as pd
import pytest

from hetionet_predictor.evaluation.metrics import hits_at_k, mean_reciprocal_rank, rank_score_table


def test_rank_score_table_orders_descending_scores():
    scores = {"A": 0.2, "B": 0.9, "C": 0.5}
    table = rank_score_table(scores)

    assert list(table["candidate_id"]) == ["B", "C", "A"]
    assert list(table["rank"]) == [1, 2, 3]


def test_hits_and_mrr():
    ranked = pd.DataFrame(
        [
            {"candidate_id": "B", "rank": 1, "score": 0.9},
            {"candidate_id": "C", "rank": 2, "score": 0.5},
            {"candidate_id": "A", "rank": 3, "score": 0.2},
        ]
    )

    assert hits_at_k(ranked, {"A"}, 2) == 0.0
    assert hits_at_k(ranked, {"A"}, 3) == 1.0
    assert mean_reciprocal_rank(ranked, {"A"}) == pytest.approx(1 / 3)
```

- [ ] **Step 2: Run metric tests and verify they fail**

Run:

```bash
pytest tests/test_metrics.py -v
```

Expected: FAIL because `hetionet_predictor.evaluation` does not exist.

- [ ] **Step 3: Implement metrics**

Create `src/hetionet_predictor/evaluation/__init__.py`:

```python
"""Evaluation helpers for ranked link prediction outputs."""
```

Create `src/hetionet_predictor/evaluation/metrics.py`:

```python
from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def rank_score_table(scores: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"candidate_id": candidate_id, "score": float(score)}
        for candidate_id, score in scores.items()
    ]
    table = pd.DataFrame(rows).sort_values(
        ["score", "candidate_id"],
        ascending=[False, True],
        ignore_index=True,
    )
    table.insert(0, "rank", range(1, len(table) + 1))
    return table[["candidate_id", "rank", "score"]]


def hits_at_k(ranked: pd.DataFrame, positive_candidate_ids: set[str], k: int) -> float:
    if not positive_candidate_ids:
        return 0.0
    top_k = set(ranked.nsmallest(k, "rank")["candidate_id"])
    return len(top_k & positive_candidate_ids) / len(positive_candidate_ids)


def mean_reciprocal_rank(ranked: pd.DataFrame, positive_candidate_ids: set[str]) -> float:
    if not positive_candidate_ids:
        return 0.0
    matches = ranked[ranked["candidate_id"].isin(positive_candidate_ids)]
    if matches.empty:
        return 0.0
    first_rank = int(matches["rank"].min())
    return 1.0 / first_rank


def auroc(labels: list[int], scores: list[float]) -> float:
    if len(set(labels)) < 2:
        return 0.0
    return float(roc_auc_score(labels, scores))


def auprc(labels: list[int], scores: list[float]) -> float:
    if len(set(labels)) < 2:
        return 0.0
    return float(average_precision_score(labels, scores))
```

- [ ] **Step 4: Run metric tests**

Run:

```bash
pytest tests/test_metrics.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit metrics**

Run:

```bash
git add src/hetionet_predictor/evaluation tests/test_metrics.py
git commit -m "feat: add ranking metrics"
```

## Task 7: Shared Model Interface And Spectral Predictor

**Files:**
- Create: `src/hetionet_predictor/models/__init__.py`
- Create: `src/hetionet_predictor/models/base.py`
- Create: `src/hetionet_predictor/models/spectral.py`
- Test: `tests/test_spectral_model.py`

- [ ] **Step 1: Write spectral model test**

Create `tests/test_spectral_model.py`:

```python
from pathlib import Path

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.spectral import SpectralLinkPredictor
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges


def test_spectral_predictor_scores_candidates():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)
    split = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=0.0, seed=13)
    task = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")

    model = SpectralLinkPredictor(dimensions=4)
    model.fit(split.training_bundle)
    prediction = model.score(task)

    assert prediction.model_name == "spectral"
    assert set(prediction.scores).issuperset(task.candidate_ids)
    assert prediction.ranked.iloc[0]["rank"] == 1
```

- [ ] **Step 2: Run spectral test and verify it fails**

Run:

```bash
pytest tests/test_spectral_model.py -v
```

Expected: FAIL because `hetionet_predictor.models` does not exist.

- [ ] **Step 3: Implement shared model dataclasses**

Create `src/hetionet_predictor/models/__init__.py`:

```python
"""Link prediction model implementations."""
```

Create `src/hetionet_predictor/models/base.py`:

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.evaluation.metrics import rank_score_table
from hetionet_predictor.tasks.splits import PredictionTask


@dataclass(frozen=True)
class PredictionTable:
    model_name: str
    task_name: str
    disease_id: str
    relation_name: str
    scores: dict[str, float]
    explanations: dict[str, Any] = field(default_factory=dict)

    @property
    def ranked(self) -> pd.DataFrame:
        table = rank_score_table(self.scores)
        table.insert(0, "model", self.model_name)
        table.insert(1, "task_name", self.task_name)
        table.insert(2, "disease_id", self.disease_id)
        table.insert(3, "relation_name", self.relation_name)
        return table


class LinkPredictor(ABC):
    model_name: str

    @abstractmethod
    def fit(self, bundle: GraphBundle) -> "LinkPredictor":
        raise NotImplementedError

    @abstractmethod
    def score(self, task: PredictionTask) -> PredictionTable:
        raise NotImplementedError
```

- [ ] **Step 4: Implement spectral predictor**

Create `src/hetionet_predictor/models/spectral.py`:

```python
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


class SpectralLinkPredictor(LinkPredictor):
    model_name = "spectral"

    def __init__(self, dimensions: int = 16) -> None:
        self.dimensions = dimensions
        self.node_to_index: dict[str, int] = {}
        self.embeddings: np.ndarray | None = None

    def fit(self, bundle: GraphBundle) -> "SpectralLinkPredictor":
        node_ids = sorted(node.id for node in bundle.nodes)
        self.node_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
        rows: list[int] = []
        cols: list[int] = []
        for edge in bundle.edges:
            source_index = self.node_to_index[edge.source]
            target_index = self.node_to_index[edge.target]
            rows.extend([source_index, target_index])
            cols.extend([target_index, source_index])
        data = np.ones(len(rows), dtype=float)
        matrix = csr_matrix((data, (rows, cols)), shape=(len(node_ids), len(node_ids)))
        if matrix.shape[0] <= 2:
            self.embeddings = matrix.toarray()
            return self
        components = min(self.dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=max(1, components), random_state=13)
        self.embeddings = svd.fit_transform(matrix)
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.embeddings is None:
            raise RuntimeError("SpectralLinkPredictor.fit must be called before score")
        disease_vector = self._vector(task.disease_id)
        scores = {
            candidate_id: _cosine(disease_vector, self._vector(candidate_id))
            for candidate_id in task.candidate_ids
            if candidate_id in self.node_to_index
        }
        nearest = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:10]
        return PredictionTable(
            model_name=self.model_name,
            task_name=task.name,
            disease_id=task.disease_id,
            relation_name=task.relation.name,
            scores=scores,
            explanations={"nearest_candidates": nearest},
        )

    def _vector(self, node_id: str) -> np.ndarray:
        if node_id not in self.node_to_index:
            raise KeyError(f"Node not present in spectral embeddings: {node_id}")
        return self.embeddings[self.node_to_index[node_id]]


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)
```

- [ ] **Step 5: Run spectral tests**

Run:

```bash
pytest tests/test_spectral_model.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit spectral model**

Run:

```bash
git add src/hetionet_predictor/models tests/test_spectral_model.py
git commit -m "feat: add spectral link predictor"
```

## Task 8: Node2vec Random-Walk Predictor

**Files:**
- Create: `src/hetionet_predictor/models/node2vec.py`
- Test: `tests/test_node2vec_model.py`

- [ ] **Step 1: Write node2vec test**

Create `tests/test_node2vec_model.py`:

```python
from pathlib import Path

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.tasks.splits import build_prediction_tasks


def test_node2vec_predictor_scores_candidates():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )

    model = Node2VecLinkPredictor(
        dimensions=8,
        walk_length=4,
        walks_per_node=2,
        window=2,
        p=1.0,
        q=1.0,
        epochs=2,
        seed=13,
    )
    model.fit(bundle)
    prediction = model.score(task)

    assert prediction.model_name == "node2vec"
    assert set(prediction.scores).issuperset(task.candidate_ids)
    assert "nearest_candidates" in prediction.explanations
```

- [ ] **Step 2: Run node2vec test and verify it fails**

Run:

```bash
pytest tests/test_node2vec_model.py -v
```

Expected: FAIL because `models.node2vec` does not exist.

- [ ] **Step 3: Implement node2vec predictor**

Create `src/hetionet_predictor/models/node2vec.py`:

```python
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
from gensim.models import Word2Vec

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


class Node2VecLinkPredictor(LinkPredictor):
    model_name = "node2vec"

    def __init__(
        self,
        dimensions: int,
        walk_length: int,
        walks_per_node: int,
        window: int,
        p: float,
        q: float,
        epochs: int,
        seed: int,
    ) -> None:
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.walks_per_node = walks_per_node
        self.window = window
        self.p = p
        self.q = q
        self.epochs = epochs
        self.seed = seed
        self.adjacency: dict[str, set[str]] = {}
        self.model: Word2Vec | None = None

    def fit(self, bundle: GraphBundle) -> "Node2VecLinkPredictor":
        self.adjacency = _undirected_adjacency(bundle)
        walks = self._generate_walks(sorted(self.adjacency))
        self.model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window,
            min_count=1,
            sg=1,
            workers=1,
            seed=self.seed,
            epochs=self.epochs,
        )
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.model is None:
            raise RuntimeError("Node2VecLinkPredictor.fit must be called before score")
        scores = {
            candidate_id: self._similarity(task.disease_id, candidate_id)
            for candidate_id in task.candidate_ids
            if candidate_id in self.model.wv
        }
        nearest = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:10]
        return PredictionTable(
            model_name=self.model_name,
            task_name=task.name,
            disease_id=task.disease_id,
            relation_name=task.relation.name,
            scores=scores,
            explanations={"nearest_candidates": nearest},
        )

    def _generate_walks(self, node_ids: list[str]) -> list[list[str]]:
        rng = random.Random(self.seed)
        walks: list[list[str]] = []
        for _ in range(self.walks_per_node):
            shuffled = list(node_ids)
            rng.shuffle(shuffled)
            for node_id in shuffled:
                walks.append(self._walk(node_id, rng))
        return walks

    def _walk(self, start: str, rng: random.Random) -> list[str]:
        walk = [start]
        while len(walk) < self.walk_length:
            current = walk[-1]
            neighbors = sorted(self.adjacency.get(current, set()))
            if not neighbors:
                break
            if len(walk) == 1:
                walk.append(rng.choice(neighbors))
                continue
            previous = walk[-2]
            weights = [self._transition_weight(previous, current, neighbor) for neighbor in neighbors]
            walk.append(_weighted_choice(neighbors, weights, rng))
        return walk

    def _transition_weight(self, previous: str, current: str, candidate: str) -> float:
        if candidate == previous:
            return 1.0 / self.p
        if candidate in self.adjacency.get(previous, set()):
            return 1.0
        return 1.0 / self.q

    def _similarity(self, left: str, right: str) -> float:
        if self.model is None or left not in self.model.wv or right not in self.model.wv:
            return 0.0
        left_vector = self.model.wv[left]
        right_vector = self.model.wv[right]
        denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
        if denominator == 0.0:
            return 0.0
        return float(np.dot(left_vector, right_vector) / denominator)


def _undirected_adjacency(bundle: GraphBundle) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for node in bundle.nodes:
        adjacency[node.id]
    for edge in bundle.edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    return dict(adjacency)


def _weighted_choice(items: list[str], weights: list[float], rng: random.Random) -> str:
    total = sum(weights)
    threshold = rng.random() * total
    cumulative = 0.0
    for item, weight in zip(items, weights, strict=True):
        cumulative += weight
        if cumulative >= threshold:
            return item
    return items[-1]
```

- [ ] **Step 4: Run node2vec tests**

Run:

```bash
pytest tests/test_node2vec_model.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit node2vec model**

Run:

```bash
git add src/hetionet_predictor/models/node2vec.py tests/test_node2vec_model.py
git commit -m "feat: add node2vec link predictor"
```

## Task 9: PyTorch Geometric Heterogeneous GCN Predictor

**Files:**
- Create: `src/hetionet_predictor/models/gcn.py`
- Test: `tests/test_gcn_model.py`

- [ ] **Step 1: Write GCN availability and conversion tests**

Create `tests/test_gcn_model.py`:

```python
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.gcn import HeteroGCNLinkPredictor, build_heterodata, pyg_available
from hetionet_predictor.tasks.splits import build_prediction_tasks


def test_gcn_predictor_reports_missing_dependency_when_pyg_unavailable():
    if pyg_available():
        pytest.skip("PyTorch Geometric is installed")
    with pytest.raises(ImportError, match="PyTorch Geometric"):
        HeteroGCNLinkPredictor(hidden_channels=8, epochs=1, learning_rate=0.01, device="cpu")


def test_build_heterodata_when_pyg_available():
    if not pyg_available():
        pytest.skip("PyTorch Geometric is not installed")
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    data, node_maps = build_heterodata(bundle)

    assert "Disease" in data.node_types
    assert ("Compound", "CtD", "Disease") in data.edge_types
    assert node_maps["Disease"]["Disease::D1"] == 0


def test_gcn_predictor_scores_candidates_when_pyg_available():
    if not pyg_available():
        pytest.skip("PyTorch Geometric is not installed")
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )

    model = HeteroGCNLinkPredictor(hidden_channels=8, epochs=1, learning_rate=0.01, device="cpu")
    model.fit(bundle)
    prediction = model.score(task)

    assert prediction.model_name == "gcn"
    assert set(prediction.scores).issuperset(task.candidate_ids)
```

- [ ] **Step 2: Run GCN tests and verify they fail**

Run:

```bash
pytest tests/test_gcn_model.py -v
```

Expected: FAIL because `models.gcn` does not exist.

- [ ] **Step 3: Implement PyG availability, HeteroData conversion, and predictor**

Create `src/hetionet_predictor/models/gcn.py`:

```python
from __future__ import annotations

from collections import defaultdict

import numpy as np

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


def pyg_available() -> bool:
    try:
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401
    except ImportError:
        return False
    return True


def _require_pyg():
    try:
        import torch
        from torch import nn
        import torch.nn.functional as functional
        from torch_geometric.data import HeteroData
        from torch_geometric.nn import HeteroConv, SAGEConv
    except ImportError as exc:
        raise ImportError(
            "PyTorch Geometric is required for HeteroGCNLinkPredictor. "
            "Install with `pip install -e .[gcn]` after installing a compatible PyTorch build."
        ) from exc
    return torch, nn, functional, HeteroData, HeteroConv, SAGEConv


def build_heterodata(bundle: GraphBundle):
    torch, _, _, HeteroData, _, _ = _require_pyg()
    data = HeteroData()
    node_maps: dict[str, dict[str, int]] = defaultdict(dict)
    nodes_by_type: dict[str, list[str]] = defaultdict(list)
    degree_by_id = {node.id: 0 for node in bundle.nodes}
    for edge in bundle.edges:
        degree_by_id[edge.source] += 1
        degree_by_id[edge.target] += 1
    for node in bundle.nodes:
        node_maps[node.kind][node.id] = len(nodes_by_type[node.kind])
        nodes_by_type[node.kind].append(node.id)
    for node_type, node_ids in nodes_by_type.items():
        data[node_type].node_id = node_ids
        data[node_type].x = torch.tensor(
            [[float(degree_by_id[node_id]), 1.0] for node_id in node_ids],
            dtype=torch.float,
        )
    edges_by_type: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    node_by_id = bundle.node_by_id
    for edge in bundle.edges:
        source_type = node_by_id[edge.source].kind
        target_type = node_by_id[edge.target].kind
        source_index = node_maps[source_type][edge.source]
        target_index = node_maps[target_type][edge.target]
        edges_by_type[(source_type, edge.kind, target_type)].append((source_index, target_index))
        edges_by_type[(target_type, f"rev_{edge.kind}", source_type)].append((target_index, source_index))
    for edge_type, pairs in edges_by_type.items():
        edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
        data[edge_type].edge_index = edge_index
    return data, {kind: dict(mapping) for kind, mapping in node_maps.items()}


def build_encoder(edge_types, hidden_channels: int):
    _, nn, functional, _, HeteroConv, SAGEConv = _require_pyg()

    class HeteroEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = HeteroConv(
                {edge_type: SAGEConv((-1, -1), hidden_channels) for edge_type in edge_types},
                aggr="sum",
            )
            self.conv2 = HeteroConv(
                {edge_type: SAGEConv((-1, -1), hidden_channels) for edge_type in edge_types},
                aggr="sum",
            )

        def forward(self, x_dict, edge_index_dict):
            hidden = self.conv1(x_dict, edge_index_dict)
            hidden = {node_type: functional.relu(features) for node_type, features in hidden.items()}
            return self.conv2(hidden, edge_index_dict)

    return HeteroEncoder()


class HeteroGCNLinkPredictor(LinkPredictor):
    model_name = "gcn"

    def __init__(self, hidden_channels: int, epochs: int, learning_rate: float, device: str) -> None:
        torch, nn, functional, _, HeteroConv, SAGEConv = _require_pyg()
        self.torch = torch
        self.nn = nn
        self.functional = functional
        self.HeteroConv = HeteroConv
        self.SAGEConv = SAGEConv
        self.hidden_channels = hidden_channels
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.device_name = _resolve_device(torch, device)
        self.bundle: GraphBundle | None = None
        self.node_maps: dict[str, dict[str, int]] = {}
        self.embeddings: dict[str, np.ndarray] = {}

    def fit(self, bundle: GraphBundle) -> "HeteroGCNLinkPredictor":
        data, node_maps = build_heterodata(bundle)
        if not data.edge_types:
            raise ValueError("GCN training requires at least one edge type")
        torch = self.torch
        data = data.to(self.device_name)
        torch.manual_seed(13)
        encoder = build_encoder(data.edge_types, self.hidden_channels).to(self.device_name)
        optimizer = torch.optim.Adam(encoder.parameters(), lr=self.learning_rate)
        for _ in range(max(1, self.epochs)):
            optimizer.zero_grad()
            z_dict = encoder(data.x_dict, data.edge_index_dict)
            losses = []
            for edge_type, edge_index in data.edge_index_dict.items():
                source_type, _, target_type = edge_type
                positive_logits = _dot_decode(z_dict[source_type], z_dict[target_type], edge_index)
                negative_edge_index = _negative_edge_index(
                    torch=torch,
                    positive_edge_index=edge_index,
                    source_count=z_dict[source_type].shape[0],
                    target_count=z_dict[target_type].shape[0],
                    negative_count=max(1, positive_logits.numel()),
                    device=self.device_name,
                )
                negative_logits = _dot_decode(
                    z_dict[source_type],
                    z_dict[target_type],
                    negative_edge_index,
                )
                logits = torch.cat([positive_logits, negative_logits])
                labels = torch.cat(
                    [
                        torch.ones_like(positive_logits),
                        torch.zeros_like(negative_logits),
                    ]
                )
                losses.append(self.functional.binary_cross_entropy_with_logits(logits, labels))
            loss = sum(losses) / len(losses)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            z_dict = encoder(data.x_dict, data.edge_index_dict)
        self.bundle = bundle
        self.node_maps = node_maps
        self.embeddings = {
            node_type: embeddings.detach().cpu().numpy()
            for node_type, embeddings in z_dict.items()
        }
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.bundle is None:
            raise RuntimeError("HeteroGCNLinkPredictor.fit must be called before score")
        disease_vector = self._node_vector(task.disease_id)
        scores = {
            candidate_id: _cosine(disease_vector, self._node_vector(candidate_id))
            for candidate_id in task.candidate_ids
            if candidate_id in self.bundle.node_by_id
        }
        nearest = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:10]
        return PredictionTable(
            model_name=self.model_name,
            task_name=task.name,
            disease_id=task.disease_id,
            relation_name=task.relation.name,
            scores=scores,
            explanations={"nearest_candidates": nearest, "device": self.device_name},
        )

    def _node_vector(self, node_id: str) -> np.ndarray:
        if self.bundle is None:
            raise RuntimeError("HeteroGCNLinkPredictor.fit must be called before score")
        node_type = self.bundle.node_by_id[node_id].kind
        index = self.node_maps[node_type][node_id]
        return self.embeddings[node_type][index]


def _resolve_device(torch, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested


def _dot_decode(source_embeddings, target_embeddings, edge_index):
    source = source_embeddings[edge_index[0]]
    target = target_embeddings[edge_index[1]]
    return (source * target).sum(dim=-1)


def _negative_edge_index(
    torch,
    positive_edge_index,
    source_count: int,
    target_count: int,
    negative_count: int,
    device: str,
):
    existing = {
        (int(source), int(target))
        for source, target in zip(
            positive_edge_index[0].detach().cpu().tolist(),
            positive_edge_index[1].detach().cpu().tolist(),
            strict=True,
        )
    }
    negatives: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = negative_count * 50 + 100
    while len(negatives) < negative_count and attempts < max_attempts:
        attempts += 1
        source = int(torch.randint(source_count, (1,)).item())
        target = int(torch.randint(target_count, (1,)).item())
        pair = (source, target)
        if pair not in existing:
            existing.add(pair)
            negatives.append(pair)
    if not negatives:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(negatives, dtype=torch.long, device=device).t().contiguous()


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)
```

- [ ] **Step 4: Run GCN tests**

Run:

```bash
pytest tests/test_gcn_model.py -v
```

Expected: PASS, with PyG-dependent tests skipped if PyTorch Geometric is not installed.

- [ ] **Step 5: Commit GCN model**

Run:

```bash
git add src/hetionet_predictor/models/gcn.py tests/test_gcn_model.py
git commit -m "feat: add PyG GCN predictor interface"
```

## Task 10: Markdown Reports And CSV Ranking Exports

**Files:**
- Create: `src/hetionet_predictor/reporting/__init__.py`
- Create: `src/hetionet_predictor/reporting/markdown.py`
- Test: `tests/test_reporting.py`

- [ ] **Step 1: Write report tests**

Create `tests/test_reporting.py`:

```python
from pathlib import Path

from hetionet_predictor.models.base import PredictionTable
from hetionet_predictor.reporting.markdown import write_disease_report


def test_write_disease_report(tmp_path):
    prediction = PredictionTable(
        model_name="spectral",
        task_name="compound_treats_disease:Disease::D1",
        disease_id="Disease::D1",
        relation_name="compound_treats_disease",
        scores={"Compound::C1": 0.9, "Compound::C2": 0.4},
        explanations={"nearest_candidates": [("Compound::C1", 0.9)]},
    )

    report_path = write_disease_report(
        disease_id="Disease::D1",
        predictions=[prediction],
        output_dir=tmp_path,
        run_metadata={"config": "configs/fixture.yaml", "snapshot": "fixture"},
    )

    text = Path(report_path).read_text(encoding="utf-8")
    assert "# Disease::D1" in text
    assert "not represented as a known target edge" in text
    assert (tmp_path / "Disease__D1_rankings.csv").exists()
```

- [ ] **Step 2: Run report tests and verify they fail**

Run:

```bash
pytest tests/test_reporting.py -v
```

Expected: FAIL because `hetionet_predictor.reporting` does not exist.

- [ ] **Step 3: Implement report writer**

Create `src/hetionet_predictor/reporting/__init__.py`:

```python
"""Disease-centered report generation."""
```

Create `src/hetionet_predictor/reporting/markdown.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hetionet_predictor.models.base import PredictionTable


def write_disease_report(
    disease_id: str,
    predictions: list[PredictionTable],
    output_dir: Path,
    run_metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = disease_id.replace(":", "_").replace("/", "_")
    report_path = output_dir / f"{safe_name}.md"
    ranking_path = output_dir / f"{safe_name}_rankings.csv"
    ranking_table = _combined_rankings(predictions)
    ranking_table.to_csv(ranking_path, index=False)
    report_path.write_text(
        _render_markdown(disease_id, predictions, ranking_path.name, run_metadata),
        encoding="utf-8",
    )
    return report_path


def _combined_rankings(predictions: list[PredictionTable]) -> pd.DataFrame:
    if not predictions:
        return pd.DataFrame(
            columns=["model", "task_name", "disease_id", "relation_name", "candidate_id", "rank", "score"]
        )
    return pd.concat([prediction.ranked for prediction in predictions], ignore_index=True)


def _render_markdown(
    disease_id: str,
    predictions: list[PredictionTable],
    ranking_file: str,
    run_metadata: dict[str, Any],
) -> str:
    lines = [
        f"# {disease_id}",
        "",
        "Candidates in this report are described as not represented as a known target edge in this Hetionet snapshot unless they appear as held-out positives or known training edges.",
        "",
        "## Run Metadata",
        "",
    ]
    for key, value in sorted(run_metadata.items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Ranking Export", "", f"- `{ranking_file}`", "", "## Model Summaries", ""])
    for prediction in predictions:
        lines.extend(
            [
                f"### {prediction.model_name}: {prediction.relation_name}",
                "",
                "| Rank | Candidate | Score |",
                "| ---: | --- | ---: |",
            ]
        )
        for row in prediction.ranked.head(10).itertuples(index=False):
            lines.append(f"| {row.rank} | `{row.candidate_id}` | {row.score:.6f} |")
        nearest = prediction.explanations.get("nearest_candidates", [])
        if nearest:
            lines.extend(["", "Nearest candidate context:"])
            for candidate_id, score in nearest[:5]:
                lines.append(f"- `{candidate_id}`: {score:.6f}")
        lines.append("")
    return "\n".join(lines)
```

- [ ] **Step 4: Run report tests**

Run:

```bash
pytest tests/test_reporting.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit reporting**

Run:

```bash
git add src/hetionet_predictor/reporting tests/test_reporting.py
git commit -m "feat: generate disease reports"
```

## Task 11: Notebook Scaffolds

**Files:**
- Replace placeholder: `scripts/create_notebooks.py`
- Create: `notebooks/00_download_and_parse_hetionet.ipynb`
- Create: `notebooks/01_graph_understanding.ipynb`
- Create: `notebooks/02_define_tasks_and_splits.ipynb`
- Create: `notebooks/03_spectral_link_prediction.ipynb`
- Create: `notebooks/04_node2vec_link_prediction.ipynb`
- Create: `notebooks/05_gcn_link_prediction.ipynb`
- Create: `notebooks/06_compare_models_and_generate_reports.ipynb`
- Test: `tests/test_notebook_scaffold.py`

- [ ] **Step 1: Write notebook scaffold test**

Create `tests/test_notebook_scaffold.py`:

```python
import json
from pathlib import Path

from scripts.create_notebooks import NOTEBOOKS, create_notebooks


def test_create_notebooks(tmp_path):
    create_notebooks(tmp_path)

    for filename in NOTEBOOKS:
        path = tmp_path / filename
        assert path.exists()
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["cells"][0]["cell_type"] == "markdown"
```

- [ ] **Step 2: Run notebook scaffold test and verify it fails**

Run:

```bash
pytest tests/test_notebook_scaffold.py -v
```

Expected: FAIL because the Task 1 placeholder does not define `NOTEBOOKS` or `create_notebooks`.

- [ ] **Step 3: Replace placeholder with notebook scaffolder**

Create `scripts/create_notebooks.py`:

```python
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS = {
    "00_download_and_parse_hetionet.ipynb": [
        "# 00 Download And Parse Hetionet",
        "Load config, download or locate Hetionet JSON, parse it, and cache the processed graph bundle.",
    ],
    "01_graph_understanding.ipynb": [
        "# 01 Graph Understanding",
        "Inspect node counts, edge counts, hubs, PageRank, components, and disease neighborhoods.",
    ],
    "02_define_tasks_and_splits.ipynb": [
        "# 02 Define Tasks And Splits",
        "Create disease-centered prediction tasks and leakage-safe validation/test splits.",
    ],
    "03_spectral_link_prediction.ipynb": [
        "# 03 Spectral Link Prediction",
        "Fit the spectral baseline and export ranked candidates.",
    ],
    "04_node2vec_link_prediction.ipynb": [
        "# 04 Node2vec Link Prediction",
        "Fit node2vec embeddings and export ranked candidates.",
    ],
    "05_gcn_link_prediction.ipynb": [
        "# 05 GCN Link Prediction",
        "Fit the PyTorch Geometric GCN predictor and export ranked candidates.",
    ],
    "06_compare_models_and_generate_reports.ipynb": [
        "# 06 Compare Models And Generate Reports",
        "Compare rankings, compute evaluation metrics, and write disease-centered reports.",
    ],
}


def create_notebooks(output_dir: Path = Path("notebooks")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, markdown_cells in NOTEBOOKS.items():
        notebook = nbf.v4.new_notebook()
        notebook["cells"] = [nbf.v4.new_markdown_cell(text) for text in markdown_cells]
        notebook["cells"].append(
            nbf.v4.new_code_cell(
                "from pathlib import Path\n"
                "from hetionet_predictor.config import load_config\n\n"
                "config = load_config(Path('../configs/default.yaml'))\n"
                "config"
            )
        )
        nbf.write(notebook, output_dir / filename)


if __name__ == "__main__":
    create_notebooks()
```

- [ ] **Step 4: Run notebook scaffold test**

Run:

```bash
pytest tests/test_notebook_scaffold.py -v
```

Expected: PASS.

- [ ] **Step 5: Generate notebooks**

Run:

```bash
python scripts/create_notebooks.py
```

Expected: seven notebooks are created under `notebooks/`.

- [ ] **Step 6: Commit notebook scaffolds**

Run:

```bash
git add scripts/create_notebooks.py notebooks tests/test_notebook_scaffold.py
git commit -m "feat: add notebook workflow scaffolds"
```

## Task 12: Fixture Smoke Run

**Files:**
- Replace placeholder: `scripts/run_smoke.py`
- Test: `tests/test_smoke_script.py`

- [ ] **Step 1: Write smoke script test**

Create `tests/test_smoke_script.py`:

```python
from scripts.run_smoke import run_smoke


def test_run_smoke(tmp_path):
    outputs = run_smoke(output_dir=tmp_path)

    assert outputs["report_path"].exists()
    assert outputs["ranking_rows"] > 0
```

- [ ] **Step 2: Run smoke test and verify it fails**

Run:

```bash
pytest tests/test_smoke_script.py -v
```

Expected: FAIL because the Task 1 placeholder does not define `run_smoke`.

- [ ] **Step 3: Replace placeholder with fixture smoke run**

Create `scripts/run_smoke.py`:

```python
from __future__ import annotations

from pathlib import Path

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.models.spectral import SpectralLinkPredictor
from hetionet_predictor.reporting.markdown import write_disease_report
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges


def run_smoke(output_dir: Path = Path("reports/smoke")) -> dict[str, object]:
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)
    split = split_target_edges(
        bundle,
        tasks,
        validation_fraction=0.0,
        test_fraction=0.0,
        seed=config.random_seed,
    )
    task = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")

    spectral = SpectralLinkPredictor(dimensions=4).fit(split.training_bundle)
    node2vec_settings = config.models["node2vec"]
    node2vec = Node2VecLinkPredictor(
        dimensions=8,
        walk_length=4,
        walks_per_node=2,
        window=2,
        p=float(node2vec_settings["p"]),
        q=float(node2vec_settings["q"]),
        epochs=2,
        seed=config.random_seed,
    ).fit(split.training_bundle)
    predictions = [spectral.score(task), node2vec.score(task)]
    report_path = write_disease_report(
        disease_id=task.disease_id,
        predictions=predictions,
        output_dir=output_dir,
        run_metadata={"config": "configs/fixture.yaml", "snapshot": "tiny fixture"},
    )
    ranking_rows = sum(len(prediction.ranked) for prediction in predictions)
    return {"report_path": report_path, "ranking_rows": ranking_rows}


if __name__ == "__main__":
    outputs = run_smoke()
    print(f"Wrote smoke report: {outputs['report_path']}")
    print(f"Ranking rows: {outputs['ranking_rows']}")
```

- [ ] **Step 4: Run smoke test**

Run:

```bash
pytest tests/test_smoke_script.py -v
```

Expected: PASS.

- [ ] **Step 5: Run full verification**

Run:

```bash
make test
make smoke
```

Expected: all tests pass and the smoke script writes a report path.

- [ ] **Step 6: Commit smoke workflow**

Run:

```bash
git add scripts/run_smoke.py tests/test_smoke_script.py
git commit -m "feat: add fixture smoke workflow"
```

## Task 13: Final Verification And Plan Closure

**Files:**
- Modify only if verification exposes a defect.

- [ ] **Step 1: Run all tests**

Run:

```bash
pytest -v
```

Expected: PASS. PyG-dependent tests may be skipped if PyTorch Geometric is not installed.

- [ ] **Step 2: Run lint**

Run:

```bash
ruff check src tests scripts
```

Expected: PASS.

- [ ] **Step 3: Run fixture smoke workflow**

Run:

```bash
python scripts/run_smoke.py
```

Expected output includes:

```text
Wrote smoke report:
Ranking rows:
```

- [ ] **Step 4: Confirm generated outputs remain untracked**

Run:

```bash
git status --short
```

Expected: no tracked source changes. Ignored generated reports do not appear.

- [ ] **Step 5: Commit final fixes if any verification defect was fixed**

If Step 1, Step 2, or Step 3 required a code fix, review `git status --short`, confirm the changed files are source, test, config, script, or documentation files for this plan, and run:

```bash
git add -u
git commit -m "fix: stabilize Hetionet prediction workflow"
```

## Self-Review Checklist

- Spec coverage:
  - Data loading and processed artifact handling: Tasks 2 and 12.
  - Graph understanding: Task 4.
  - Configurable disease panel and target relations: Task 3.
  - Leakage-safe splits: Task 5.
  - Spectral model: Task 7.
  - Node2vec model: Task 8.
  - PyTorch Geometric GCN path: Task 9.
  - Evaluation metrics: Task 6.
  - Disease-centered reports: Task 10.
  - Notebook-first workflow: Task 11.
  - AGENTS.md and workflow guidance: Task 1.
  - Verification: Tasks 12 and 13.
- Red-flag scan: no unresolved code tokens or unfinished sections remain in this plan.
- Type consistency:
  - `GraphBundle`, `NodeRecord`, and `EdgeRecord` are introduced in Task 2 and reused consistently.
  - `PredictionTask` is introduced in Task 5 and reused by all models.
  - `PredictionTable` is introduced in Task 7 and reused by reporting and smoke tests.
  - Config relation direction values are `candidate_to_disease` and `disease_to_candidate` throughout.
