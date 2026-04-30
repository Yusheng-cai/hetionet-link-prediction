from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import networkx as nx

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.graph.build import build_simple_projection


@dataclass(frozen=True)
class NodeScore:
    node_id: str
    kind: str
    score: float


@dataclass(frozen=True)
class GlobalGraphSummary:
    node_counts_by_type: dict[str, int]
    edge_counts_by_kind: dict[str, int]
    connected_components: int
    top_degree_nodes: list[NodeScore]
    top_pagerank_nodes: list[NodeScore]


@dataclass(frozen=True)
class DiseaseNeighborhoodSummary:
    disease_id: str
    hop_limit: int
    neighbor_counts_by_type: dict[str, int]
    relation_counts: dict[str, int]
    neighbor_ids: list[str]


def global_summary(bundle: GraphBundle, top_n: int = 10) -> GlobalGraphSummary:
    node_counts = Counter(node.kind for node in bundle.nodes)
    edge_counts = Counter(edge.kind for edge in bundle.edges)
    graph = build_simple_projection(bundle)
    node_by_id = bundle.node_by_id
    degree_scores = sorted(graph.degree, key=lambda item: (-item[1], item[0]))[:top_n]
    pagerank = nx.pagerank(graph) if graph.number_of_nodes() else {}
    pagerank_scores = sorted(pagerank.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    return GlobalGraphSummary(
        node_counts_by_type=dict(node_counts),
        edge_counts_by_kind=dict(edge_counts),
        connected_components=nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        top_degree_nodes=[
            NodeScore(node_id=node_id, kind=node_by_id[node_id].kind, score=float(score))
            for node_id, score in degree_scores
        ],
        top_pagerank_nodes=[
            NodeScore(node_id=node_id, kind=node_by_id[node_id].kind, score=float(score))
            for node_id, score in pagerank_scores
        ],
    )


def disease_neighborhood_summary(
    bundle: GraphBundle,
    disease_id: str,
    hop_limit: int = 1,
) -> DiseaseNeighborhoodSummary:
    if hop_limit < 0:
        raise ValueError("hop_limit must be >= 0")
    if disease_id not in bundle.node_by_id:
        raise KeyError(f"Disease node not found: {disease_id}")
    if bundle.node_by_id[disease_id].kind != "Disease":
        raise ValueError(f"Expected Disease node: {disease_id}")
    graph = build_simple_projection(bundle)
    visited = {disease_id}
    queue: deque[tuple[str, int]] = deque([(disease_id, 0)])
    while queue:
        node_id, depth = queue.popleft()
        if depth == hop_limit:
            continue
        for neighbor_id in graph.neighbors(node_id):
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                queue.append((neighbor_id, depth + 1))

    neighbor_ids = sorted(visited - {disease_id})
    included_node_ids = {disease_id, *neighbor_ids}
    node_by_id = bundle.node_by_id
    neighbor_counts = Counter(node_by_id[node_id].kind for node_id in neighbor_ids)
    relation_counts = Counter(
        edge.kind
        for edge in bundle.edges
        if edge.source in included_node_ids and edge.target in included_node_ids
    )
    return DiseaseNeighborhoodSummary(
        disease_id=disease_id,
        hop_limit=hop_limit,
        neighbor_counts_by_type=dict(neighbor_counts),
        relation_counts=dict(relation_counts),
        neighbor_ids=neighbor_ids,
    )
