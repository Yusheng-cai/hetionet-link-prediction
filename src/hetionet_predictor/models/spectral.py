from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


class SpectralLinkPredictor(LinkPredictor):
    model_name = "spectral"

    def __init__(self, dimensions: int = 16) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions
        self.node_to_index: dict[str, int] = {}
        self.embeddings: np.ndarray | None = None

    def fit(self, bundle: GraphBundle) -> "SpectralLinkPredictor":
        node_ids = sorted(node.id for node in bundle.nodes)
        self.node_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
        rows: list[int] = []
        cols: list[int] = []
        for edge in bundle.edges:
            source_index = self.node_to_index[edge.source]
            target_index = self.node_to_index[edge.target]
            rows.extend([source_index, target_index])
            cols.extend([target_index, source_index])
        data = np.ones(len(rows), dtype=float)
        matrix = csr_matrix((data, (rows, cols)), shape=(len(node_ids), len(node_ids)))
        if matrix.shape[0] <= 2:
            self.embeddings = matrix.toarray()
            return self
        if matrix.nnz == 0:
            components = min(self.dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1)
            self.embeddings = np.zeros((len(node_ids), max(1, components)), dtype=float)
            return self
        components = min(self.dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=max(1, components), random_state=13)
        self.embeddings = svd.fit_transform(matrix)
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.embeddings is None:
            raise RuntimeError("SpectralLinkPredictor.fit must be called before score")
        missing_candidates = tuple(
            candidate_id
            for candidate_id in task.candidate_ids
            if candidate_id not in self.node_to_index
        )
        if missing_candidates:
            missing = ", ".join(missing_candidates)
            raise KeyError(f"Task candidates not present in spectral embeddings: {missing}")
        disease_vector = self._vector(task.disease_id)
        scores = {
            candidate_id: _cosine(disease_vector, self._vector(candidate_id))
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

    def _vector(self, node_id: str) -> np.ndarray:
        if node_id not in self.node_to_index:
            raise KeyError(f"Node not present in spectral embeddings: {node_id}")
        if self.embeddings is None:
            raise RuntimeError("SpectralLinkPredictor.fit must be called before score")
        return self.embeddings[self.node_to_index[node_id]]


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)
