from dataclasses import replace
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.tasks.splits import build_prediction_tasks


def _fixture_task():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )
    return bundle, task


def _model(**overrides):
    parameters = {
        "dimensions": 8,
        "walk_length": 4,
        "walks_per_node": 2,
        "window": 2,
        "p": 1.0,
        "q": 1.0,
        "epochs": 2,
        "seed": 13,
    }
    parameters.update(overrides)
    return Node2VecLinkPredictor(**parameters)


def test_node2vec_predictor_scores_candidates():
    bundle, task = _fixture_task()

    model = _model()
    model.fit(bundle)
    prediction = model.score(task)

    assert prediction.model_name == "node2vec"
    assert set(prediction.scores) == set(task.candidate_ids)
    assert "nearest_candidates" in prediction.explanations


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("dimensions", 0),
        ("walk_length", 0),
        ("walks_per_node", 0),
        ("window", 0),
        ("epochs", 0),
    ],
)
def test_node2vec_predictor_rejects_invalid_integer_hyperparameters(parameter, value):
    with pytest.raises(ValueError, match=f"{parameter} must be positive"):
        _model(**{parameter: value})


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("p", 0.0),
        ("q", 0.0),
        ("p", float("nan")),
        ("q", float("nan")),
        ("p", float("inf")),
        ("q", float("inf")),
        ("p", float("-inf")),
        ("q", float("-inf")),
    ],
)
def test_node2vec_predictor_rejects_invalid_float_hyperparameters(parameter, value):
    with pytest.raises(ValueError, match=f"{parameter} must be finite and positive"):
        _model(**{parameter: value})


def test_node2vec_predictor_rejects_empty_graph_on_fit():
    bundle = GraphBundle(nodes=(), edges=(), metadata={})

    with pytest.raises(ValueError, match="requires at least one node"):
        _model().fit(bundle)


def test_node2vec_predictor_raises_for_missing_candidate_ids():
    bundle, task = _fixture_task()
    task = replace(task, candidate_ids=(*task.candidate_ids, "Compound::Missing"))

    model = _model().fit(bundle)

    with pytest.raises(KeyError, match="Compound::Missing"):
        model.score(task)


def test_node2vec_predictor_raises_for_missing_disease_id():
    bundle, task = _fixture_task()
    task = replace(task, disease_id="Disease::Missing")

    model = _model().fit(bundle)

    with pytest.raises(KeyError, match="Disease::Missing"):
        model.score(task)


def test_node2vec_predictor_scores_are_deterministic_with_same_seed():
    bundle, task = _fixture_task()

    first = _model(seed=13).fit(bundle).score(task)
    second = _model(seed=13).fit(bundle).score(task)

    assert first.scores == second.scores
