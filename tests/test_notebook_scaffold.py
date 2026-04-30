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
