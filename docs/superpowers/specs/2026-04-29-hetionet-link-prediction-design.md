# Hetionet Disease-Centered Link Prediction Design

Date: 2026-04-29

## Purpose

Build a notebook-first research project for disease-centered link prediction on Hetionet. Given a configurable panel of diseases, the project will rank candidate drugs and genes that may have missing or unrepresented disease connections in the graph. The first version balances scientific rigor with local exploration speed.

The project will compare three model families:

- spectral graph methods
- node2vec random-walk embeddings
- graph convolutional link prediction with PyTorch Geometric

It will also include a graph-understanding layer so predictions are interpreted in the context of Hetionet's structure, node types, edge types, hubs, centrality, and disease neighborhoods.

## Scope

The first version will support a small configurable disease panel, with defaults supplied by the project and editable in config files. Target relation types will also be configurable. The default reports will focus on disease-drug and disease-gene predictions as separate ranked tasks.

The project will produce both quantitative evaluation outputs and discovery-oriented candidate reports. It will not claim biological novelty. A candidate should be described as "not represented as a known target edge in this Hetionet snapshot" unless external validation is added later.

Out of scope for the first version:

- live web application or dashboard
- automated literature mining
- time-aware validation against newer graph snapshots
- wet-lab prioritization logic
- large hyperparameter sweep infrastructure

## Repository Shape

The project should be organized as a notebook-first research repo backed by reusable Python modules:

```text
configs/
data/
  raw/
  processed/
  fixtures/
docs/
  superpowers/
    specs/
  workflows/
notebooks/
reports/
results/
skills/
src/
  hetionet_predictor/
tests/
AGENTS.md
```

Notebooks will provide the readable research workflow. Modules under `src/hetionet_predictor/` will own the reusable logic for loading, graph analysis, task construction, modeling, evaluation, and reporting.

Downloaded raw Hetionet data, processed graph artifacts, generated reports, and generated result tables should be ignored by git unless they are intentionally tiny test fixtures.

## Agent Guidance And Skills

Agent guidance is part of the project infrastructure. The repository should include a root `AGENTS.md` describing:

- project purpose
- setup and environment assumptions
- data handling policy
- commands for tests and common workflows
- notebook hygiene expectations
- generated artifact conventions
- the rule that downloaded raw data and large processed outputs should not be committed

Scoped `AGENTS.md` files should be added where they help future agents avoid ambiguity:

- `src/AGENTS.md` for module boundaries and coding style
- `notebooks/AGENTS.md` for reproducible notebook practices
- `data/AGENTS.md` for raw, processed, and fixture data rules
- `configs/AGENTS.md` for configuration conventions
- `reports/AGENTS.md` for generated report conventions

The project should also include concise workflow guidance under `docs/workflows/` or `skills/` for recurring tasks:

- add a disease panel
- change target relations
- run graph-understanding analysis
- add a prediction model
- run evaluation and reports
- debug leakage in train/test splits

These guides should be practical and short. They exist to keep future work coherent, not to create bureaucracy.

## Architecture

The code should be organized into clear layers.

### Data Layer

The data layer downloads or loads Hetionet, parses nodes and edges, normalizes identifiers, preserves metadata, and caches processed graph artifacts. This layer knows about Hetionet formats but does not know about prediction models.

Expected responsibilities:

- fetch or locate raw Hetionet files
- parse node and edge tables
- preserve node type, relation type, direction, identifiers, and metadata
- construct NetworkX-style and PyTorch Geometric-ready graph representations
- persist processed artifacts for repeated notebook runs

### Graph Understanding Layer

The graph understanding layer computes global and disease-centered graph summaries before prediction.

Global outputs:

- node counts by type
- edge counts by relation type
- degree distributions overall and by node type
- top hubs globally and by node type
- connected components and isolated nodes
- centrality metrics, starting with degree and PageRank
- betweenness centrality on sampled or projected graphs when full computation is too expensive

Disease-centered outputs:

- known neighboring drugs, genes, pathways, symptoms, anatomy terms, and compounds
- relation-type mix around each disease
- local degree and centrality summaries
- candidate pool sizes by target type
- local neighborhood summaries for configured hop limits

This layer should help verify that the graph loaded correctly, reveal hub bias, and provide context for model outputs.

### Task Layer

The task layer defines disease panels, target relations, candidate sets, train/validation/test splits, and negative sampling.

The default configuration should include a small disease panel and target relations for disease-drug and disease-gene prediction. Users should be able to edit configuration files to swap disease panels and relation targets.

This layer is responsible for leakage prevention. Held-out target edges must be removed from the training graph before spectral decomposition, node2vec walk generation, GCN training, or any model scoring.

### Model Layer

All model families should expose a shared conceptual interface:

- fit on a training graph
- score candidate links for each disease and target relation
- return ranked predictions
- return model-specific explanation artifacts

#### Spectral Methods

Spectral models will use adjacency-derived matrix factorization as classical graph-structure baselines.

Possible variants:

- truncated SVD or eigendecomposition on relation-specific adjacency projections
- spectral node embeddings from typed or weighted projections
- link scores from embedding similarity, dot product, or relation-specific transforms

The spectral model should be fast, reproducible, and useful as a sanity check for graph-structural signal.

#### Node2vec Random-Walk Model

The random-walk model family will center on node2vec.

Expected behavior:

- generate biased random walks over Hetionet topology
- preserve enough type and relation metadata to support homogeneous and relation-aware variants
- train node embeddings with a skip-gram-style objective
- score disease-candidate links by embedding similarity, dot product, or a lightweight relation-specific scoring function
- tune or configure node2vec `p` and `q` values to compare local and exploratory walks

Explanation artifacts should include nearest neighbors in embedding space, top similar known disease-associated genes or drugs, and walk-neighborhood summaries.

Personalized PageRank or random walk with restart will be treated as an interpretability aid for graph-understanding notebooks and reports. It will not count as one of the three required prediction model families. The required random-walk prediction model is node2vec.

#### GCN / PyTorch Geometric Model

The GCN model will use PyTorch Geometric as the preferred graph ML stack. The first implementation should support local execution with CPU fallback and hardware acceleration when available through MPS or CUDA.

Expected behavior:

- build a PyTorch Geometric `HeteroData` representation with typed nodes and relation-specific edge types
- encode node types and relation types
- train on known target edges with held-out positives
- sample negatives by relation type and candidate pool
- score candidate disease-drug and disease-gene links
- return rankings and embedding-based explanation artifacts

The GCN should be treated as the most experimental model family in the first version, not as the only serious model.

### Evaluation Layer

Evaluation should separate recovery of hidden known links from discovery-oriented candidate ranking.

Quantitative evaluation:

- hide known target edges for configured diseases and relation types
- train models on graphs with those edges removed
- rank candidate drugs and genes
- measure recovery of held-out positives

Metrics:

- Hits@10, Hits@50, and Hits@100
- Mean Reciprocal Rank
- AUROC and AUPRC when negative sampling is well-defined
- per-disease performance
- per-target-relation performance
- model agreement and rank correlation

The evaluation layer should make leakage checks explicit. A model result is not valid if held-out target edges influenced graph preprocessing, embeddings, walks, GCN training, or candidate scoring.

### Reporting Layer

Reports should be disease-centered and useful for inspection.

Each disease report should include:

- graph context summary
- known target-edge summary from the training graph
- candidate drug ranking
- candidate gene ranking
- per-model scores and combined rank
- model agreement indicators
- held-out, known, and apparently unrepresented status within the Hetionet snapshot
- spectral explanation snippets
- node2vec nearest-neighbor and walk-neighborhood snippets
- GCN embedding-neighbor or score-context snippets, with an explicit note in the report if a configured GCN run cannot produce them
- links or paths to exported CSV or Parquet result tables

Generated outputs should include machine-readable artifacts for downstream analysis and readable Markdown or HTML summaries for human review.

## Notebook Workflow

The first version should expose a sequential notebook workflow:

1. `00_download_and_parse_hetionet.ipynb`
2. `01_graph_understanding.ipynb`
3. `02_define_tasks_and_splits.ipynb`
4. `03_spectral_link_prediction.ipynb`
5. `04_node2vec_link_prediction.ipynb`
6. `05_gcn_link_prediction.ipynb`
7. `06_compare_models_and_generate_reports.ipynb`

Each notebook should call reusable code from `src/hetionet_predictor/`. Notebook cells should orchestrate the workflow, show charts, inspect intermediate outputs, and narrate results. Core logic should not live only in notebooks.

## Configuration

The project should use config files for disease panels, target relations, model settings, split settings, and output paths.

The default config should specify:

- a small editable disease panel
- disease-drug target relation defaults
- disease-gene target relation defaults
- train/validation/test split fractions
- negative sampling settings
- spectral model settings
- node2vec settings, including walk count, walk length, dimensions, `p`, and `q`
- GCN settings, including hidden dimensions, epochs, batch size, device preference, and random seed
- report output settings

Configuration should make experiments reproducible and easy to rerun locally.

## Testing Strategy

Tests should focus on correctness risks rather than model performance.

Important test areas:

- parsing small fixture graphs
- preserving node and relation metadata
- disease panel and target relation resolution
- split creation and leakage prevention
- negative sampling constraints
- model interface consistency
- metric calculations
- report generation on tiny fixtures

Small fixture graphs should be committed under `data/fixtures/`. Large raw and processed data should stay out of git.

## Error Handling And Reproducibility

The project should fail clearly when:

- Hetionet data is missing
- a configured disease cannot be mapped to a graph node
- target relations are absent
- candidate pools are empty
- a split would remove too many edges for a disease
- PyTorch Geometric or hardware acceleration is unavailable

Random seeds should be configurable and applied consistently where possible. Reports should record the config, data source, graph snapshot identifier, model parameters, and run timestamp.

## Success Criteria

The first complete version is successful when a user can:

- download or provide Hetionet data
- run the notebook sequence locally
- inspect global and disease-centered graph summaries
- configure a small disease panel and target relation set
- evaluate spectral, node2vec, and GCN link prediction models on held-out known links
- generate disease-centered candidate reports for drugs and genes
- see model agreement and model-specific explanation artifacts
- rerun the workflow without committing large generated data

## Implementation Planning Decisions

The following decisions are intentionally deferred to implementation planning because they depend on inspecting the current Hetionet distribution, available local dependencies, or graph metadata. The implementation plan must resolve them before coding begins:

- Hetionet download source and accepted raw file formats
- default disease panel
- default target relation names after inspecting Hetionet metadata
- processed graph storage format
- PyTorch Geometric hetero model architecture
- whether Personalized PageRank summaries are included in the first reporting pass or added after the three required model families
- whether reports are Markdown first, HTML first, or generated in both formats
