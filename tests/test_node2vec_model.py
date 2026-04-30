from dataclasses import replace
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.tasks.splits import build_prediction_tasks


def test_node2vec_predictor_scores_candidates():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )

    model = Node2VecLinkPredictor(
        dimensions=8,
        walk_length=4,
        walks_per_node=2,
        window=2,
        p=1.0,
        q=1.0,
        epochs=2,
        seed=13,
    )
    model.fit(bundle)
    prediction = model.score(task)

    assert prediction.model_name == "node2vec"
    assert set(prediction.scores).issuperset(task.candidate_ids)
    assert "nearest_candidates" in prediction.explanations


def test_node2vec_predictor_rejects_invalid_hyperparameters():
    with pytest.raises(ValueError, match="dimensions must be positive"):
        Node2VecLinkPredictor(
            dimensions=0,
            walk_length=4,
            walks_per_node=2,
            window=2,
            p=1.0,
            q=1.0,
            epochs=2,
            seed=13,
        )


def test_node2vec_predictor_raises_for_missing_candidate_ids():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )
    task = replace(task, candidate_ids=(*task.candidate_ids, "Compound::Missing"))

    model = Node2VecLinkPredictor(
        dimensions=8,
        walk_length=4,
        walks_per_node=2,
        window=2,
        p=1.0,
        q=1.0,
        epochs=2,
        seed=13,
    ).fit(bundle)

    with pytest.raises(KeyError, match="Compound::Missing"):
        model.score(task)
