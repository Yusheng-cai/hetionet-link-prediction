from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nbformat as nbf


@dataclass(frozen=True)
class NotebookSpec:
    title: str
    summary: str
    cells: tuple[str, ...]


SETUP_CODE = """from pathlib import Path
import sys

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / 'configs/default.yaml').exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

SRC = PROJECT_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hetionet_predictor.config import load_config

config = load_config(PROJECT_ROOT / 'configs/default.yaml')
config"""


LOAD_BUNDLE_CODE = """from hetionet_predictor.data.hetionet_io import load_hetionet_json, load_processed_bundle


def load_bundle():
    if config.data.processed_bundle.exists():
        return load_processed_bundle(config.data.processed_bundle)
    if config.data.extracted_json.exists():
        return load_hetionet_json(config.data.extracted_json)
    raise FileNotFoundError(
        'Run 00_download_and_parse_hetionet.ipynb first, or place the Hetionet JSON at '
        f'{config.data.extracted_json}'
    )


bundle = load_bundle()
{'nodes': len(bundle.nodes), 'edges': len(bundle.edges), 'source': bundle.metadata.get('source_path')}"""


TASKS_CODE = """from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges

tasks = build_prediction_tasks(bundle, config)
split = split_target_edges(
    bundle,
    tasks,
    validation_fraction=config.splits.validation_fraction,
    test_fraction=config.splits.test_fraction,
    seed=config.random_seed,
)
task = tasks[0]
{'tasks': len(tasks), 'selected_task': task.name, 'training_edges': len(split.training_bundle.edges)}"""


NOTEBOOKS = {
    "00_download_and_parse_hetionet.ipynb": NotebookSpec(
        title="# 00 Download And Parse Hetionet",
        summary="Download the Hetionet JSON from GitHub, parse it, and cache a processed graph bundle.",
        cells=(
            """from hetionet_predictor.data.hetionet_io import (
    decompress_bz2_json,
    download_hetionet_json_bz2,
    load_hetionet_json,
    save_processed_bundle,
)

config.data.raw_dir.mkdir(parents=True, exist_ok=True)
config.data.processed_dir.mkdir(parents=True, exist_ok=True)

compressed_path = download_hetionet_json_bz2(config.data.github_json_bz2)
json_path = decompress_bz2_json(compressed_path, config.data.extracted_json)
bundle = load_hetionet_json(json_path)
bundle_path = save_processed_bundle(bundle, config.data.processed_bundle)

{
    'compressed_path': compressed_path,
    'json_path': json_path,
    'bundle_path': bundle_path,
    'nodes': len(bundle.nodes),
    'edges': len(bundle.edges),
}""",
            """bundle.node_by_id[next(iter(bundle.node_by_id))]""",
        ),
    ),
    "01_graph_understanding.ipynb": NotebookSpec(
        title="# 01 Graph Understanding",
        summary="Inspect node types, relation types, hubs, PageRank, and disease neighborhoods.",
        cells=(
            LOAD_BUNDLE_CODE,
            """import pandas as pd

from hetionet_predictor.graph.understanding import global_summary

summary = global_summary(bundle)
pd.DataFrame(
    sorted(summary.node_counts_by_type.items()),
    columns=['node_type', 'count'],
)""",
            """pd.DataFrame(
    sorted(summary.edge_counts_by_kind.items()),
    columns=['relation_kind', 'count'],
).sort_values('count', ascending=False).head(20)""",
            """from hetionet_predictor.graph.understanding import disease_neighborhood_summary

neighborhoods = [
    disease_neighborhood_summary(bundle, disease_id, hop_limit=1)
    for disease_id in config.disease_panel
]
pd.DataFrame(
    {
        'disease_id': item.disease_id,
        'neighbors': len(item.neighbor_ids),
        'neighbor_types': item.neighbor_counts_by_type,
        'relations': item.relation_counts,
    }
    for item in neighborhoods
)""",
            """pd.DataFrame(
    [{'node_id': node.node_id, 'kind': node.kind, 'degree': node.score} for node in summary.top_degree_nodes]
)""",
        ),
    ),
    "02_define_tasks_and_splits.ipynb": NotebookSpec(
        title="# 02 Define Tasks And Splits",
        summary="Create disease-centered prediction tasks, leakage-safe splits, and negative samples.",
        cells=(
            LOAD_BUNDLE_CODE,
            TASKS_CODE,
            """import pandas as pd

pd.DataFrame(
    {
        'task': task.name,
        'disease_id': task.disease_id,
        'relation': task.relation.name,
        'positive_edges': len(task.positive_edge_ids),
        'candidates': len(task.candidate_ids),
    }
    for task in tasks
)""",
            """from hetionet_predictor.tasks.splits import negative_pairs_for_task

negative_count = min(
    len(task.positive_edge_ids) * config.splits.negatives_per_positive,
    max(len(task.candidate_ids) - len(task.positive_pairs), 0),
)
negative_pairs = negative_pairs_for_task(
    split.training_bundle,
    task,
    count=negative_count,
    seed=config.random_seed,
)
negative_pairs[:10]""",
        ),
    ),
    "03_spectral_link_prediction.ipynb": NotebookSpec(
        title="# 03 Spectral Link Prediction",
        summary="Fit the spectral baseline and export ranked candidates.",
        cells=(
            LOAD_BUNDLE_CODE,
            TASKS_CODE,
            """from hetionet_predictor.models.spectral import SpectralLinkPredictor

spectral_config = config.models.get('spectral', {})
model = SpectralLinkPredictor(
    dimensions=int(spectral_config.get('dimensions', 16)),
)
prediction = model.fit(split.training_bundle).score(task)
prediction.ranked.head(20)""",
            """output_dir = config.outputs['results_dir'] / 'spectral'
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / f"{task.name.replace(':', '_')}.csv"
prediction.ranked.to_csv(output_path, index=False)
output_path""",
        ),
    ),
    "04_node2vec_link_prediction.ipynb": NotebookSpec(
        title="# 04 Node2vec Link Prediction",
        summary="Fit node2vec embeddings and export ranked candidates.",
        cells=(
            LOAD_BUNDLE_CODE,
            TASKS_CODE,
            """from hetionet_predictor.models.node2vec import Node2VecLinkPredictor

node2vec_config = config.models['node2vec']
model = Node2VecLinkPredictor(
    dimensions=int(node2vec_config['dimensions']),
    walk_length=int(node2vec_config['walk_length']),
    walks_per_node=int(node2vec_config['walks_per_node']),
    window=int(node2vec_config['window']),
    p=float(node2vec_config['p']),
    q=float(node2vec_config['q']),
    epochs=int(node2vec_config['epochs']),
    seed=config.random_seed,
)
prediction = model.fit(split.training_bundle).score(task)
prediction.ranked.head(20)""",
            """output_dir = config.outputs['results_dir'] / 'node2vec'
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / f"{task.name.replace(':', '_')}.csv"
prediction.ranked.to_csv(output_path, index=False)
output_path""",
        ),
    ),
    "05_gcn_link_prediction.ipynb": NotebookSpec(
        title="# 05 GCN Link Prediction",
        summary="Fit the optional PyTorch Geometric GCN predictor and export ranked candidates.",
        cells=(
            LOAD_BUNDLE_CODE,
            TASKS_CODE,
            """from hetionet_predictor.models.gcn import HeteroGCNLinkPredictor, pyg_available

if not pyg_available():
    prediction = None
    print("PyTorch Geometric is not installed. Install the gcn extra to run this notebook.")
else:
    gcn_config = config.models['gcn']
    model = HeteroGCNLinkPredictor(
        hidden_channels=int(gcn_config['hidden_channels']),
        epochs=int(gcn_config['epochs']),
        learning_rate=float(gcn_config['learning_rate']),
        device=str(gcn_config['device']),
    )
    prediction = model.fit(split.training_bundle).score(task)
    display(prediction.ranked.head(20))""",
            """if prediction is not None:
    output_dir = config.outputs['results_dir'] / 'gcn'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{task.name.replace(':', '_')}.csv"
    prediction.ranked.to_csv(output_path, index=False)
    output_path""",
        ),
    ),
    "06_compare_models_and_generate_reports.ipynb": NotebookSpec(
        title="# 06 Compare Models And Generate Reports",
        summary="Compare rankings, compute quick retrieval metrics, and write disease-centered reports.",
        cells=(
            LOAD_BUNDLE_CODE,
            TASKS_CODE,
            """from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.models.spectral import SpectralLinkPredictor

spectral_prediction = SpectralLinkPredictor(
    dimensions=int(config.models.get('spectral', {}).get('dimensions', 16)),
).fit(split.training_bundle).score(task)

node2vec_config = config.models['node2vec']
node2vec_prediction = Node2VecLinkPredictor(
    dimensions=int(node2vec_config['dimensions']),
    walk_length=int(node2vec_config['walk_length']),
    walks_per_node=int(node2vec_config['walks_per_node']),
    window=int(node2vec_config['window']),
    p=float(node2vec_config['p']),
    q=float(node2vec_config['q']),
    epochs=int(node2vec_config['epochs']),
    seed=config.random_seed,
).fit(split.training_bundle).score(task)

predictions = [spectral_prediction, node2vec_prediction]""",
            """import pandas as pd

combined_rankings = pd.concat(
    [prediction.ranked for prediction in predictions],
    ignore_index=True,
)
combined_rankings.head(20)""",
            """from hetionet_predictor.evaluation.metrics import hits_at_k, mean_reciprocal_rank

positive_candidate_ids = {candidate_id for candidate_id, _ in task.positive_pairs}
pd.DataFrame(
    {
        'model': prediction.model_name,
        'hits_at_10': hits_at_k(prediction.ranked, positive_candidate_ids, k=10),
        'mrr': mean_reciprocal_rank(prediction.ranked, positive_candidate_ids),
    }
    for prediction in predictions
)""",
            """from hetionet_predictor.reporting.markdown import write_disease_report

report_path = write_disease_report(
    disease_id=task.disease_id,
    predictions=predictions,
    output_dir=config.outputs['reports_dir'],
    run_metadata={
        'config': str(PROJECT_ROOT / 'configs/default.yaml'),
        'graph': str(config.data.processed_bundle),
        'task': task.name,
        'random_seed': config.random_seed,
    },
)
report_path""",
        ),
    ),
}


def create_notebooks(output_dir: Path = Path("notebooks")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, spec in NOTEBOOKS.items():
        notebook = nbf.v4.new_notebook()
        notebook["cells"] = [
            nbf.v4.new_markdown_cell(spec.title, id=f"{Path(filename).stem}-title"),
            nbf.v4.new_markdown_cell(spec.summary, id=f"{Path(filename).stem}-summary"),
            nbf.v4.new_code_cell(SETUP_CODE, id=f"{Path(filename).stem}-setup"),
        ]
        notebook["cells"].extend(
            nbf.v4.new_code_cell(source, id=f"{Path(filename).stem}-cell-{index}")
            for index, source in enumerate(spec.cells)
        )
        nbf.write(notebook, output_dir / filename)


if __name__ == "__main__":
    create_notebooks()
