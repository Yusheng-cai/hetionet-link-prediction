import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_smoke import run_smoke


def test_run_smoke(tmp_path):
    outputs = run_smoke(output_dir=tmp_path)

    assert outputs["report_path"].exists()
    assert outputs["ranking_rows"] > 0


def test_run_smoke_works_from_another_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    outputs = run_smoke(output_dir=tmp_path / "out")

    assert outputs["report_path"].exists()
    assert outputs["ranking_rows"] > 0
