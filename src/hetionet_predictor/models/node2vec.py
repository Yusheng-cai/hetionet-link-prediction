from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np
from gensim.models import Word2Vec

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.base import LinkPredictor, PredictionTable
from hetionet_predictor.tasks.splits import PredictionTask


class Node2VecLinkPredictor(LinkPredictor):
    model_name = "node2vec"

    def __init__(
        self,
        dimensions: int,
        walk_length: int,
        walks_per_node: int,
        window: int,
        p: float,
        q: float,
        epochs: int,
        seed: int,
    ) -> None:
        _validate_positive_int("dimensions", dimensions)
        _validate_positive_int("walk_length", walk_length)
        _validate_positive_int("walks_per_node", walks_per_node)
        _validate_positive_int("window", window)
        _validate_positive_float("p", p)
        _validate_positive_float("q", q)
        _validate_positive_int("epochs", epochs)
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.walks_per_node = walks_per_node
        self.window = window
        self.p = p
        self.q = q
        self.epochs = epochs
        self.seed = seed
        self.adjacency: dict[str, set[str]] = {}
        self.model: Word2Vec | None = None

    def fit(self, bundle: GraphBundle) -> "Node2VecLinkPredictor":
        self.adjacency = _undirected_adjacency(bundle)
        if not self.adjacency:
            raise ValueError("Node2VecLinkPredictor requires at least one node")
        walks = self._generate_walks(sorted(self.adjacency))
        self.model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window,
            min_count=1,
            sg=1,
            workers=1,
            seed=self.seed,
            epochs=self.epochs,
        )
        return self

    def score(self, task: PredictionTask) -> PredictionTable:
        if self.model is None:
            raise RuntimeError("Node2VecLinkPredictor.fit must be called before score")
        self._require_node(task.disease_id, "Task disease")
        missing_candidates = tuple(
            candidate_id
            for candidate_id in task.candidate_ids
            if candidate_id not in self.model.wv
        )
        if missing_candidates:
            missing = ", ".join(missing_candidates)
            raise KeyError(f"Task candidates not present in node2vec embeddings: {missing}")
        scores = {
            candidate_id: self._similarity(task.disease_id, candidate_id)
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

    def _generate_walks(self, node_ids: list[str]) -> list[list[str]]:
        rng = random.Random(self.seed)
        walks: list[list[str]] = []
        for _ in range(self.walks_per_node):
            shuffled = list(node_ids)
            rng.shuffle(shuffled)
            for node_id in shuffled:
                walks.append(self._walk(node_id, rng))
        return walks

    def _walk(self, start: str, rng: random.Random) -> list[str]:
        walk = [start]
        while len(walk) < self.walk_length:
            current = walk[-1]
            neighbors = sorted(self.adjacency.get(current, set()))
            if not neighbors:
                break
            if len(walk) == 1:
                walk.append(rng.choice(neighbors))
                continue
            previous = walk[-2]
            weights = [self._transition_weight(previous, current, neighbor) for neighbor in neighbors]
            walk.append(_weighted_choice(neighbors, weights, rng))
        return walk

    def _transition_weight(self, previous: str, current: str, candidate: str) -> float:
        if candidate == previous:
            return 1.0 / self.p
        if candidate in self.adjacency.get(previous, set()):
            return 1.0
        return 1.0 / self.q

    def _similarity(self, left: str, right: str) -> float:
        if self.model is None:
            raise RuntimeError("Node2VecLinkPredictor.fit must be called before score")
        self._require_node(left, "Left node")
        self._require_node(right, "Right node")
        left_vector = self.model.wv[left]
        right_vector = self.model.wv[right]
        denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
        if denominator == 0.0:
            return 0.0
        return float(np.dot(left_vector, right_vector) / denominator)

    def _require_node(self, node_id: str, label: str) -> None:
        if self.model is None:
            raise RuntimeError("Node2VecLinkPredictor.fit must be called before score")
        if node_id not in self.model.wv:
            raise KeyError(f"{label} not present in node2vec embeddings: {node_id}")


def _undirected_adjacency(bundle: GraphBundle) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for node in bundle.nodes:
        adjacency[node.id]
    for edge in bundle.edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)
    return dict(adjacency)


def _weighted_choice(items: list[str], weights: list[float], rng: random.Random) -> str:
    total = sum(weights)
    threshold = rng.random() * total
    cumulative = 0.0
    for item, weight in zip(items, weights, strict=True):
        cumulative += weight
        if cumulative >= threshold:
            return item
    return items[-1]


def _validate_positive_int(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be positive")


def _validate_positive_float(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
