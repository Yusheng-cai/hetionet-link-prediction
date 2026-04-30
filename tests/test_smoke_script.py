import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_smoke import run_smoke


def test_run_smoke(tmp_path):
    outputs = run_smoke(output_dir=tmp_path)

    assert outputs["report_path"].exists()
    assert outputs["ranking_rows"] > 0
