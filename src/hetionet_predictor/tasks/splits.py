from __future__ import annotations

import random
from dataclasses import dataclass

from hetionet_predictor.config import ProjectConfig, TargetRelationConfig
from hetionet_predictor.data.schemas import EdgeRecord, GraphBundle


@dataclass(frozen=True)
class PredictionTask:
    name: str
    disease_id: str
    relation: TargetRelationConfig
    positive_edge_ids: set[int]
    positive_pairs: frozenset[tuple[str, str]]
    candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class SplitBundle:
    training_bundle: GraphBundle
    validation_edge_ids: tuple[int, ...]
    test_edge_ids: tuple[int, ...]


def build_prediction_tasks(
    bundle: GraphBundle,
    config: ProjectConfig,
) -> tuple[PredictionTask, ...]:
    tasks: list[PredictionTask] = []
    node_by_id = bundle.node_by_id
    for disease_id in config.disease_panel:
        if disease_id not in node_by_id:
            raise KeyError(f"Configured disease not found in graph: {disease_id}")
        if node_by_id[disease_id].kind != "Disease":
            raise ValueError(f"Configured disease is not kind Disease: {disease_id}")
        for relation in config.target_relations:
            matching_edges = tuple(
                edge
                for edge in bundle.edges
                if _edge_matches_disease_relation(edge, disease_id, relation)
            )
            positives = {edge.edge_id for edge in matching_edges}
            minimum = config.splits.minimum_edges_per_disease_relation
            if len(positives) < minimum:
                raise ValueError(
                    f"Task {relation.name}:{disease_id} has {len(positives)} positives, "
                    f"fewer positives than minimum {minimum}"
                )
            positive_pairs = frozenset(
                _edge_pair_for_relation(edge, relation) for edge in matching_edges
            )
            candidates = tuple(
                sorted(
                    {
                        node.id
                        for node in bundle.nodes
                        if node.kind == relation.candidate_type and node.id != disease_id
                    }
                )
            )
            tasks.append(
                PredictionTask(
                    name=f"{relation.name}:{disease_id}",
                    disease_id=disease_id,
                    relation=relation,
                    positive_edge_ids=positives,
                    positive_pairs=positive_pairs,
                    candidate_ids=candidates,
                )
            )
    return tuple(tasks)


def split_target_edges(
    bundle: GraphBundle,
    tasks: tuple[PredictionTask, ...],
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> SplitBundle:
    _validate_split_fractions(validation_fraction, test_fraction)
    rng = random.Random(seed)
    validation_ids: set[int] = set()
    test_ids: set[int] = set()
    assigned_ids: set[int] = set()
    for task in tasks:
        edge_ids = sorted(task.positive_edge_ids - assigned_ids)
        rng.shuffle(edge_ids)
        validation_count = int(len(edge_ids) * validation_fraction)
        test_count = int(len(edge_ids) * test_fraction)
        task_validation_ids = set(edge_ids[:validation_count])
        task_test_ids = set(edge_ids[validation_count : validation_count + test_count])
        validation_ids.update(task_validation_ids)
        test_ids.update(task_test_ids)
        assigned_ids.update(task_validation_ids | task_test_ids)
    removed = validation_ids | test_ids
    return SplitBundle(
        training_bundle=bundle.without_edges(removed),
        validation_edge_ids=tuple(sorted(validation_ids)),
        test_edge_ids=tuple(sorted(test_ids)),
    )


def negative_pairs_for_task(
    bundle: GraphBundle,
    task: PredictionTask,
    count: int,
    seed: int,
) -> tuple[tuple[str, str], ...]:
    if count < 0:
        raise ValueError("negative count must be >= 0")
    if count == 0:
        return ()
    rng = random.Random(seed)
    existing_pairs = {
        _edge_pair_for_relation(edge, task.relation)
        for edge in bundle.edges
        if edge.kind == task.relation.kind
    } | set(task.positive_pairs)
    disease_id = task.disease_id
    negatives: list[tuple[str, str]] = []
    candidates = list(task.candidate_ids)
    rng.shuffle(candidates)
    for candidate_id in candidates:
        pair = _candidate_disease_pair(candidate_id, disease_id, task.relation)
        if pair not in existing_pairs:
            negatives.append(pair)
        if len(negatives) == count:
            break
    if len(negatives) < count:
        raise ValueError(f"Not enough negative candidates for task: {task.name}")
    return tuple(negatives)


def candidate_pair(
    candidate_id: str,
    disease_id: str,
    relation: TargetRelationConfig,
) -> tuple[str, str]:
    return _candidate_disease_pair(candidate_id, disease_id, relation)


def _validate_split_fractions(validation_fraction: float, test_fraction: float) -> None:
    if validation_fraction < 0 or test_fraction < 0:
        raise ValueError("split fractions must be between 0 and 1")
    if validation_fraction > 1 or test_fraction > 1:
        raise ValueError("split fractions must be between 0 and 1")
    if validation_fraction + test_fraction > 1:
        raise ValueError("split fractions must sum to 1 or less")


def _edge_matches_disease_relation(
    edge: EdgeRecord,
    disease_id: str,
    relation: TargetRelationConfig,
) -> bool:
    if edge.kind != relation.kind:
        return False
    if relation.direction == "candidate_to_disease":
        return edge.target == disease_id
    if relation.direction == "disease_to_candidate":
        return edge.source == disease_id
    raise ValueError(f"Unsupported relation direction: {relation.direction}")


def _edge_pair_for_relation(edge: EdgeRecord, relation: TargetRelationConfig) -> tuple[str, str]:
    if relation.direction == "candidate_to_disease":
        return (edge.source, edge.target)
    if relation.direction == "disease_to_candidate":
        return (edge.target, edge.source)
    raise ValueError(f"Unsupported relation direction: {relation.direction}")


def _candidate_disease_pair(
    candidate_id: str,
    disease_id: str,
    relation: TargetRelationConfig,
) -> tuple[str, str]:
    if relation.direction in {"candidate_to_disease", "disease_to_candidate"}:
        return (candidate_id, disease_id)
    raise ValueError(f"Unsupported relation direction: {relation.direction}")
