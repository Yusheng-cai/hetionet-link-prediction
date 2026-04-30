import warnings
from dataclasses import replace
from pathlib import Path

import pytest

from hetionet_predictor.config import TargetRelationConfig, load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.data.schemas import GraphBundle, NodeRecord
from hetionet_predictor.models.spectral import SpectralLinkPredictor
from hetionet_predictor.tasks.splits import (
    PredictionTask,
    build_prediction_tasks,
    split_target_edges,
)


def test_spectral_predictor_scores_candidates():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)
    split = split_target_edges(
        bundle, tasks, validation_fraction=0.0, test_fraction=0.0, seed=13
    )
    task = next(
        task for task in tasks if task.name == "compound_treats_disease:Disease::D1"
    )

    model = SpectralLinkPredictor(dimensions=4)
    model.fit(split.training_bundle)
    prediction = model.score(task)

    assert prediction.model_name == "spectral"
    assert set(prediction.scores).issuperset(task.candidate_ids)
    assert list(prediction.ranked.columns[:4]) == [
        "model",
        "task_name",
        "disease_id",
        "relation_name",
    ]
    assert prediction.ranked.iloc[0]["rank"] == 1
    assert "nearest_candidates" in prediction.explanations


def test_spectral_predictor_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="dimensions must be positive"):
        SpectralLinkPredictor(dimensions=0)


def test_spectral_predictor_raises_for_missing_candidate_ids():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)
    task = next(
        task for task in tasks if task.name == "compound_treats_disease:Disease::D1"
    )
    task = replace(task, candidate_ids=(*task.candidate_ids, "Compound::Missing"))

    model = SpectralLinkPredictor(dimensions=4).fit(bundle)

    with pytest.raises(KeyError, match="Compound::Missing"):
        model.score(task)


def test_spectral_predictor_scores_edgeless_graph_without_warning():
    bundle = GraphBundle(
        nodes=(
            NodeRecord("Disease::D1", "Disease 1", "Disease", {}),
            NodeRecord("Compound::C1", "Compound 1", "Compound", {}),
            NodeRecord("Compound::C2", "Compound 2", "Compound", {}),
        ),
        edges=(),
        metadata={},
    )
    relation = TargetRelationConfig(
        name="compound_treats_disease",
        kind="CtD",
        candidate_type="Compound",
        direction="candidate_to_disease",
    )
    task = PredictionTask(
        name="compound_treats_disease:Disease::D1",
        disease_id="Disease::D1",
        relation=relation,
        positive_edge_ids=set(),
        positive_pairs=frozenset(),
        candidate_ids=("Compound::C1", "Compound::C2"),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = SpectralLinkPredictor(dimensions=4).fit(bundle)
        prediction = model.score(task)

    assert prediction.scores == {"Compound::C1": 0.0, "Compound::C2": 0.0}
