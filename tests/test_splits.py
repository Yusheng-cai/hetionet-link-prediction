from dataclasses import replace
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.data.schemas import EdgeRecord, GraphBundle, NodeRecord
from hetionet_predictor.tasks.splits import (
    PredictionTask,
    build_prediction_tasks,
    candidate_pair,
    negative_pairs_for_task,
    split_target_edges,
)


def _fixture_bundle_and_config():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    return bundle, config


def test_fixture_config_builds_prediction_tasks_without_overrides():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))

    tasks = build_prediction_tasks(bundle, config)

    assert tasks


def test_build_prediction_tasks_resolves_positive_edges():
    bundle, config = _fixture_bundle_and_config()

    tasks = build_prediction_tasks(bundle, config)

    task_names = {task.name for task in tasks}
    assert "compound_treats_disease:Disease::D1" in task_names
    d1_ctd = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")
    assert d1_ctd.positive_edge_ids == {0}
    assert "Compound::C3" in d1_ctd.candidate_ids


def test_default_config_resolves_real_json_verb_edge_kinds():
    bundle = GraphBundle(
        nodes=(
            NodeRecord(
                id="Compound::DB0001",
                name="compound",
                kind="Compound",
                properties={},
            ),
            NodeRecord(
                id="Disease::DOID:0050156",
                name="idiopathic pulmonary fibrosis",
                kind="Disease",
                properties={},
            ),
            NodeRecord(id="Gene::1", name="gene", kind="Gene", properties={}),
        ),
        edges=(
            EdgeRecord(
                edge_id=0,
                source="Compound::DB0001",
                target="Disease::DOID:0050156",
                kind="treats",
                direction="forward",
                properties={},
            ),
        ),
        metadata={},
    )
    default_config = load_config(Path("configs/default.yaml"))
    config = replace(
        default_config,
        disease_panel=("Disease::DOID:0050156",),
        target_relations=(default_config.target_relations[0],),
        splits=replace(
            default_config.splits,
            minimum_edges_per_disease_relation=1,
        ),
    )

    tasks = build_prediction_tasks(bundle, config)

    assert tasks[0].positive_edge_ids == {0}
    assert tasks[0].positive_pairs == frozenset(
        {("Compound::DB0001", "Disease::DOID:0050156")}
    )


def test_split_target_edges_removes_held_out_edges_from_training_graph():
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)

    split = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=1.0, seed=13)

    held_out = set(split.test_edge_ids)
    training_edge_ids = {edge.edge_id for edge in split.training_bundle.edges}
    assert held_out
    assert held_out.isdisjoint(training_edge_ids)


def test_negative_sampling_on_training_bundle_excludes_held_out_positive_pairs():
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)
    task = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")
    split = split_target_edges(bundle, (task,), validation_fraction=0.0, test_fraction=1.0, seed=13)

    negatives = negative_pairs_for_task(split.training_bundle, task, count=1, seed=0)

    assert negatives == (("Compound::C3", "Disease::D1"),)
    assert negatives[0] not in task.positive_pairs


def test_negative_sampling_zero_count_returns_empty_tuple():
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)
    task = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")

    negatives = negative_pairs_for_task(bundle, task, count=0, seed=1)

    assert negatives == ()


def test_negative_sampling_rejects_negative_count():
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)
    task = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")

    with pytest.raises(ValueError, match="negative count must be >= 0"):
        negative_pairs_for_task(bundle, task, count=-1, seed=13)


def test_dag_task_uses_candidate_disease_pair_shape_for_scoring():
    bundle, config = _fixture_bundle_and_config()

    tasks = build_prediction_tasks(bundle, config)

    task = next(task for task in tasks if task.name == "disease_associates_gene:Disease::D1")
    assert task.positive_edge_ids == {3, 4}
    assert task.positive_pairs == {
        ("Gene::G1", "Disease::D1"),
        ("Gene::G2", "Disease::D1"),
    }
    assert candidate_pair("Gene::G1", "Disease::D1", task.relation) == (
        "Gene::G1",
        "Disease::D1",
    )


@pytest.mark.parametrize(
    ("validation_fraction", "test_fraction"),
    [(-0.1, 0.2), (0.2, -0.1), (1.1, 0.0), (0.0, 1.1), (0.6, 0.5)],
)
def test_split_target_edges_rejects_invalid_fractions(validation_fraction, test_fraction):
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)

    with pytest.raises(ValueError, match="split fractions"):
        split_target_edges(
            bundle,
            tasks,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=13,
        )


def test_build_prediction_tasks_rejects_configured_non_disease_node():
    bundle, config = _fixture_bundle_and_config()
    config = replace(config, disease_panel=("Compound::C1",))

    with pytest.raises(ValueError, match="Configured disease is not kind Disease"):
        build_prediction_tasks(bundle, config)


def test_build_prediction_tasks_rejects_underpowered_relation():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    config = replace(
        config,
        splits=replace(config.splits, minimum_edges_per_disease_relation=1),
    )

    with pytest.raises(ValueError, match="fewer positives than minimum"):
        build_prediction_tasks(bundle, config)


def test_split_target_edges_is_deterministic_with_same_seed():
    bundle, config = _fixture_bundle_and_config()
    tasks = build_prediction_tasks(bundle, config)

    first = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=1.0, seed=13)
    second = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=1.0, seed=13)

    assert first.validation_edge_ids == second.validation_edge_ids
    assert first.test_edge_ids == second.test_edge_ids
    assert first.training_bundle.metadata == second.training_bundle.metadata


def test_split_target_edges_keeps_overlapping_tasks_globally_disjoint():
    bundle, config = _fixture_bundle_and_config()
    relation = config.target_relations[0]
    first = PredictionTask(
        name="first",
        disease_id="Disease::D1",
        relation=relation,
        positive_edge_ids={0, 2},
        positive_pairs=frozenset(),
        candidate_ids=(),
    )
    second = replace(first, name="second")

    split = split_target_edges(
        bundle,
        (first, second),
        validation_fraction=0.5,
        test_fraction=0.5,
        seed=4,
    )

    assert set(split.validation_edge_ids).isdisjoint(split.test_edge_ids)
