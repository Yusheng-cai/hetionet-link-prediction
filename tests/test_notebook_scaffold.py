import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.create_notebooks import NOTEBOOKS, create_notebooks


def test_create_notebooks(tmp_path):
    create_notebooks(tmp_path)

    for filename in NOTEBOOKS:
        path = tmp_path / filename
        assert path.exists()
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["cells"][0]["cell_type"] == "markdown"


def test_create_notebooks_is_byte_stable(tmp_path):
    create_notebooks(tmp_path)
    first_generation = {
        filename: (tmp_path / filename).read_bytes()
        for filename in NOTEBOOKS
    }

    create_notebooks(tmp_path)

    for filename, contents in first_generation.items():
        assert (tmp_path / filename).read_bytes() == contents


def test_generated_code_cells_are_unexecuted(tmp_path):
    create_notebooks(tmp_path)

    for filename in NOTEBOOKS:
        path = tmp_path / filename
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        assert code_cells
        for cell in code_cells:
            assert cell["execution_count"] is None
            assert cell["outputs"] == []


def test_starter_cell_uses_config_path_fallback(tmp_path):
    create_notebooks(tmp_path)

    for filename in NOTEBOOKS:
        path = tmp_path / filename
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][2]["source"])
        assert "PROJECT_ROOT = Path.cwd()" in source
        assert "PROJECT_ROOT = PROJECT_ROOT.parent" in source
        assert "sys.path.insert(0, str(SRC))" in source
        assert "config = load_config(PROJECT_ROOT / 'configs/default.yaml')" in source


def test_notebooks_contain_runnable_workflow_api_cells(tmp_path):
    create_notebooks(tmp_path)

    expected_snippets = {
        "00_download_and_parse_hetionet.ipynb": [
            "download_hetionet_json_bz2",
            "decompress_bz2_json",
            "load_hetionet_json",
            "save_processed_bundle",
        ],
        "01_graph_understanding.ipynb": [
            "global_summary",
            "disease_neighborhood_summary",
        ],
        "02_define_tasks_and_splits.ipynb": [
            "build_prediction_tasks",
            "split_target_edges",
            "negative_pairs_for_task",
        ],
        "03_spectral_link_prediction.ipynb": [
            "SpectralLinkPredictor",
            "prediction.ranked.head",
        ],
        "04_node2vec_link_prediction.ipynb": [
            "Node2VecLinkPredictor",
            "prediction.ranked.head",
        ],
        "05_gcn_link_prediction.ipynb": [
            "pyg_available",
            "HeteroGCNLinkPredictor",
        ],
        "06_compare_models_and_generate_reports.ipynb": [
            "write_disease_report",
            "hits_at_k",
            "mean_reciprocal_rank",
        ],
    }

    for filename, snippets in expected_snippets.items():
        notebook = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
        code_source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        assert len(
            [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        ) >= 3
        for snippet in snippets:
            assert snippet in code_source
