from pathlib import Path

from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.graph.build import build_multidigraph, edge_table, node_table


def test_build_multidigraph_has_metadata():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    graph = build_multidigraph(bundle)

    assert graph.number_of_nodes() == 9
    assert graph.number_of_edges() == 10
    assert graph.nodes["Disease::D1"]["kind"] == "Disease"


def test_node_and_edge_tables_are_typed():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))

    nodes = node_table(bundle)
    edges = edge_table(bundle)

    assert set(nodes.columns) == {"id", "name", "kind"}
    assert {"edge_id", "source", "target", "kind", "direction"}.issubset(edges.columns)
    assert nodes.loc[nodes["id"] == "Gene::G1", "kind"].item() == "Gene"
