from pathlib import Path

import pytest

from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.graph.understanding import disease_neighborhood_summary, global_summary


def test_global_summary_counts_types_and_hubs():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    summary = global_summary(bundle)

    assert summary.node_counts_by_type["Disease"] == 2
    assert summary.edge_counts_by_kind["DaG"] == 3
    assert summary.connected_components == 1
    assert summary.top_degree_nodes[0].node_id == "Disease::D1"


def test_disease_neighborhood_summary_reports_known_neighbors():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    summary = disease_neighborhood_summary(bundle, "Disease::D1", hop_limit=1)

    assert summary.disease_id == "Disease::D1"
    assert summary.neighbor_counts_by_type["Compound"] == 2
    assert summary.relation_counts["DaG"] == 2


def test_disease_neighborhood_summary_rejects_non_disease_node():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))

    with pytest.raises(ValueError, match="Expected Disease node"):
        disease_neighborhood_summary(bundle, "Compound::C1")
