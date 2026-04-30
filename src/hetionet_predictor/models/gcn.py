from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


def pyg_available() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("torch_geometric") is not None
    )


def _require_pyg() -> dict[str, Any]:
    if not pyg_available():
        raise ImportError(
            "PyTorch Geometric is required for HeteroGCNLinkPredictor. "
            "Install the gcn extra, for example: pip install '.[gcn]'."
        )
    import torch
    from torch import nn
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HeteroConv, SAGEConv

    return {
        "torch": torch,
        "nn": nn,
        "HeteroData": HeteroData,
        "HeteroConv": HeteroConv,
        "SAGEConv": SAGEConv,
    }


def build_heterodata(bundle: GraphBundle):
    pyg = _require_pyg()
    torch = pyg["torch"]
    HeteroData = pyg["HeteroData"]

    data = HeteroData()
    nodes_by_type: dict[str, list[str]] = {}
    for node in bundle.nodes:
        nodes_by_type.setdefault(node.kind, []).append(node.id)

    node_maps: dict[str, dict[str, int]] = {}
    for node_type, node_ids in sorted(nodes_by_type.items()):
        ordered_ids = sorted(node_ids)
        node_maps[node_type] = {node_id: index for index, node_id in enumerate(ordered_ids)}
        data[node_type].num_nodes = len(ordered_ids)
        data[node_type].x = torch.ones((len(ordered_ids), 1), dtype=torch.float32)

    node_types_by_id = {node.id: node.kind for node in bundle.nodes}
    edge_rows: dict[tuple[str, str, str], tuple[list[int], list[int]]] = {}
    for edge in bundle.edges:
        source_type = node_types_by_id[edge.source]
        target_type = node_types_by_id[edge.target]
        edge_type = (source_type, edge.kind, target_type)
        rows, cols = edge_rows.setdefault(edge_type, ([], []))
        rows.append(node_maps[source_type][edge.source])
        cols.append(node_maps[target_type][edge.target])

    for edge_type, (rows, cols) in sorted(edge_rows.items()):
        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        data[edge_type].edge_index = edge_index
        reverse_edge_type = (edge_type[2], f"rev_{edge_type[1]}", edge_type[0])
        data[reverse_edge_type].edge_index = edge_index.flip(0)

    return data, node_maps


def build_encoder(data, hidden_channels: int):
    pyg = _require_pyg()
    nn = pyg["nn"]
    HeteroConv = pyg["HeteroConv"]
    SAGEConv = pyg["SAGEConv"]

    class _HeteroGCNEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projections = nn.ModuleDict(
                {node_type: nn.Linear(1, hidden_channels) for node_type in data.node_types}
            )
            self.convs = nn.ModuleList(
                [
                    HeteroConv(
                        {
                            edge_type: SAGEConv((-1, -1), hidden_channels)
                            for edge_type in data.edge_types
                        },
                        aggr="sum",
                    )
                ]
            )

        def forward(self, x_dict, edge_index_dict):
            torch = _require_pyg()["torch"]
            x_dict = {
                node_type: self.projections[node_type](features)
                for node_type, features in x_dict.items()
            }
            for conv in self.convs:
                updated = conv(x_dict, edge_index_dict)
                x_dict = {
                    node_type: torch.relu(updated.get(node_type, features))
                    for node_type, features in x_dict.items()
                }
            return x_dict

    return _HeteroGCNEncoder()


class HeteroGCNLinkPredictor(LinkPredictor):
    model_name = "gcn"

    def __init__(
        self,
        hidden_channels: int = 32,
        epochs: int = 25,
        learning_rate: float = 0.01,
        device: str = "auto",
    ) -> None:
        _validate_positive_int("hidden_channels", hidden_channels)
        _validate_positive_int("epochs", epochs)
        _validate_positive_float("learning_rate", learning_rate)
        pyg = _require_pyg()
        self._torch = pyg["torch"]
        self.hidden_channels = hidden_channels
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.device_name = _resolve_device(device)
        self.data = None
        self.node_maps: dict[str, dict[str, int]] = {}
        self.node_types_by_id: dict[str, str] = {}
        self.encoder = None
        self.embeddings: dict[str, Any] | None = None

    def fit(self, bundle: GraphBundle) -> "HeteroGCNLinkPredictor":
        torch = self._torch
        if not bundle.nodes:
            raise ValueError("HeteroGCNLinkPredictor requires at least one node")
        self.data, self.node_maps = build_heterodata(bundle)
        self.node_types_by_id = {node.id: node.kind for node in bundle.nodes}
        self.data = self.data.to(self.device_name)
        self.encoder = build_encoder(self.data, self.hidden_channels).to(self.device_name)

        optimizer = torch.optim.Adam(self.encoder.parameters(), lr=self.learning_rate)
        self.encoder.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            embeddings = self.encoder(self.data.x_dict, self.data.edge_index_dict)
            losses = []
            for edge_type in self.data.edge_types:
                if edge_type[1].startswith("rev_"):
                    continue
                edge_index = self.data[edge_type].edge_index
                if edge_index.numel() == 0:
                    continue
                positive_score = _dot_decode(embeddings, edge_type, edge_index)
                negative_index = _negative_edge_index(
                    edge_index=edge_index,
                    source_count=self.data[edge_type[0]].num_nodes,
                    target_count=self.data[edge_type[2]].num_nodes,
                    count=edge_index.size(1),
                    device=self.device_name,
                )
                negative_score = _dot_decode(embeddings, edge_type, negative_index)
                labels = torch.cat(
                    [
                        torch.ones_like(positive_score),
                        torch.zeros_like(negative_score),
                    ]
                )
                scores = torch.cat([positive_score, negative_score])
                losses.append(torch.nn.functional.binary_cross_entropy_with_logits(scores, labels))
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                optimizer.step()

        self.encoder.eval()
        with torch.no_grad():
            self.embeddings = {
                node_type: values.detach().cpu()
                for node_type, values in self.encoder(
                    self.data.x_dict,
                    self.data.edge_index_dict,
                ).items()
            }
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.embeddings is None:
            raise RuntimeError("HeteroGCNLinkPredictor.fit must be called before score")
        self._require_node(task.disease_id, "Task disease")
        missing_candidates = tuple(
            candidate_id
            for candidate_id in task.candidate_ids
            if candidate_id not in self.node_types_by_id
        )
        if missing_candidates:
            missing = ", ".join(missing_candidates)
            raise KeyError(f"Task candidates not present in gcn embeddings: {missing}")

        disease_vector = self._vector(task.disease_id)
        scores = {
            candidate_id: float(np.dot(self._vector(candidate_id), disease_vector))
            for candidate_id in task.candidate_ids
        }
        nearest = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:10]
        return PredictionTable(
            model_name=self.model_name,
            task_name=task.name,
            disease_id=task.disease_id,
            relation_name=task.relation.name,
            scores=scores,
            explanations={"nearest_candidates": nearest},
        )

    def _vector(self, node_id: str):
        self._require_node(node_id, "Node")
        if self.embeddings is None:
            raise RuntimeError("HeteroGCNLinkPredictor.fit must be called before score")
        node_type = self.node_types_by_id[node_id]
        return self.embeddings[node_type][self.node_maps[node_type][node_id]].numpy()

    def _require_node(self, node_id: str, label: str) -> None:
        if node_id not in self.node_types_by_id:
            raise KeyError(f"{label} not present in gcn embeddings: {node_id}")


def _resolve_device(device: str) -> str:
    torch = _require_pyg()["torch"]
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but not available")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    return device


def _dot_decode(embeddings, edge_type: tuple[str, str, str], edge_index):
    source = embeddings[edge_type[0]][edge_index[0]]
    target = embeddings[edge_type[2]][edge_index[1]]
    return (source * target).sum(dim=-1)


def _negative_edge_index(
    *,
    edge_index,
    source_count: int,
    target_count: int,
    count: int,
    device: str,
):
    torch = _require_pyg()["torch"]
    positives = {
        (int(source), int(target))
        for source, target in zip(
            edge_index[0].detach().cpu(),
            edge_index[1].detach().cpu(),
            strict=True,
        )
    }
    total_pairs = source_count * target_count
    if count > total_pairs - len(positives):
        count = max(0, total_pairs - len(positives))
    negatives: list[tuple[int, int]] = []
    for source in range(source_count):
        for target in range(target_count):
            if (source, target) not in positives:
                negatives.append((source, target))
            if len(negatives) == count:
                break
        if len(negatives) == count:
            break
    if not negatives:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(negatives, dtype=torch.long, device=device).t().contiguous()


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _validate_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_positive_float(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
