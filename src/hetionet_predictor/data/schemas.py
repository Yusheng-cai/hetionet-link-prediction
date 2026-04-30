from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NodeRecord:
    id: str
    name: str
    kind: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class EdgeRecord:
    edge_id: int
    source: str
    target: str
    kind: str
    direction: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class GraphBundle:
    nodes: tuple[NodeRecord, ...]
    edges: tuple[EdgeRecord, ...]
    metadata: dict[str, Any]

    @property
    def node_by_id(self) -> dict[str, NodeRecord]:
        return {node.id: node for node in self.nodes}

    @property
    def edge_by_id(self) -> dict[int, EdgeRecord]:
        return {edge.edge_id: edge for edge in self.edges}

    def without_edges(self, edge_ids: set[int]) -> "GraphBundle":
        kept_edges = tuple(edge for edge in self.edges if edge.edge_id not in edge_ids)
        metadata = dict(self.metadata)
        metadata["removed_edge_ids"] = sorted(edge_ids)
        return GraphBundle(nodes=self.nodes, edges=kept_edges, metadata=metadata)
