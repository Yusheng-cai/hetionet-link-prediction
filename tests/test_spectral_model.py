from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.spectral import SpectralLinkPredictor
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges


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
    assert prediction.ranked.iloc[0]["rank"] == 1


def test_spectral_predictor_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="dimensions must be positive"):
        SpectralLinkPredictor(dimensions=0)
