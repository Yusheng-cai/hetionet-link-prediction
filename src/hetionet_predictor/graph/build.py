from __future__ import annotations

import networkx as nx
import pandas as pd

from hetionet_predictor.data.schemas import GraphBundle


def build_multidigraph(bundle: GraphBundle) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(name=bundle.metadata.get("name", "hetionet"))
    for node in bundle.nodes:
        graph.add_node(node.id, name=node.name, kind=node.kind, **node.properties)
    for edge in bundle.edges:
        graph.add_edge(
            edge.source,
            edge.target,
            key=edge.edge_id,
            edge_id=edge.edge_id,
            kind=edge.kind,
            direction=edge.direction,
            **edge.properties,
        )
    return graph


def build_simple_projection(bundle: GraphBundle) -> nx.Graph:
    graph = nx.Graph(name=f"{bundle.metadata.get('name', 'hetionet')}_projection")
    for node in bundle.nodes:
        graph.add_node(node.id, name=node.name, kind=node.kind)
    for edge in bundle.edges:
        graph.add_edge(edge.source, edge.target)
    return graph


def node_table(bundle: GraphBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [{"id": node.id, "name": node.name, "kind": node.kind} for node in bundle.nodes],
        columns=["id", "name", "kind"],
    )


def edge_table(bundle: GraphBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "edge_id": edge.edge_id,
                "source": edge.source,
                "target": edge.target,
                "kind": edge.kind,
                "direction": edge.direction,
            }
            for edge in bundle.edges
        ],
        columns=["edge_id", "source", "target", "kind", "direction"],
    )
