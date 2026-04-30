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
    assert [relation.kind for relation in config.target_relations] == [
        "treats",
        "palliates",
        "associates",
    ]
    assert config.target_relations[0].direction == "candidate_to_disease"


def test_load_fixture_config():
    config = load_config(Path("configs/fixture.yaml"))

    assert "Disease::D1" in config.disease_panel
    assert "Disease::D2" in config.disease_panel
    assert config.data.extracted_json == (
        Path.cwd() / "data/raw/hetionet-v1.0.0.json"
    ).resolve()
    assert config.target_relations[0].kind == "CtD"


def test_default_config_paths_are_repo_rooted_from_notebook_cwd(monkeypatch):
    repo_root = Path.cwd()
    monkeypatch.chdir(repo_root / "notebooks")

    config = load_config(Path("../configs/default.yaml"))

    assert config.data.raw_dir == repo_root / "data/raw"
    assert config.outputs["reports_dir"] == repo_root / "reports"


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


def test_config_rejects_missing_nested_field_with_path_context(tmp_path):
    config_path = tmp_path / "missing.yaml"
    processed_bundle_line = (
        "  processed_bundle: data/processed/hetionet-v1.0.0.bundle.pkl\n"
    )
    config_path.write_text(
        _valid_config_text().replace(processed_bundle_line, ""),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=rf"Invalid config {config_path}: missing required field data.processed_bundle",
    ):
        load_config(config_path)
