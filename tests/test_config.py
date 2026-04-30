from pathlib import Path

import pytest

from hetionet_predictor.config import load_config


def test_load_default_config():
    config = load_config(Path("configs/default.yaml"))

    assert config.random_seed == 13
    assert "Disease::D1" in config.disease_panel
    assert config.target_relations[0].kind == "CtD"
    assert config.target_relations[0].direction == "candidate_to_disease"


def test_config_rejects_invalid_relation_direction(tmp_path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        """
random_seed: 13
disease_panel: ["Disease::D1"]
target_relations:
  - name: bad
    kind: CtD
    candidate_type: Compound
    direction: sideways
splits:
  validation_fraction: 0.2
  test_fraction: 0.2
models: {}
outputs: {}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="direction must be one of"):
        load_config(config_path)
