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
        source = "".join(notebook["cells"][-1]["source"])
        assert "config_path = Path('configs/default.yaml')" in source
        assert "if not config_path.exists():" in source
        assert "config_path = Path('../configs/default.yaml')" in source
        assert "config = load_config(config_path)" in source
