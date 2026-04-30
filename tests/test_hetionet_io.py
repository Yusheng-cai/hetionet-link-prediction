from pathlib import Path

import pytest

from hetionet_predictor.data.hetionet_io import load_hetionet_json


FIXTURE = Path("data/fixtures/tiny_hetionet.json")


def test_load_hetionet_json_preserves_types_and_properties():
    bundle = load_hetionet_json(FIXTURE)

    assert len(bundle.nodes) == 9
    assert len(bundle.edges) == 10
    assert bundle.node_by_id["Disease::D1"].kind == "Disease"
    assert bundle.edge_by_id[0].kind == "CtD"
    assert bundle.edge_by_id[0].properties["source"] == "fixture"


def test_load_hetionet_json_rejects_missing_file():
    with pytest.raises(FileNotFoundError, match="Hetionet JSON not found"):
        load_hetionet_json(Path("data/fixtures/missing.json"))
