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
