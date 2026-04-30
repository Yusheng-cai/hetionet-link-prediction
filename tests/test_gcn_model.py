import inspect
from pathlib import Path

import pytest

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.gcn import (
    HeteroGCNLinkPredictor,
    build_encoder,
    build_heterodata,
    pyg_available,
)
from hetionet_predictor.tasks.splits import build_prediction_tasks


def test_build_encoder_public_signature_uses_edge_types():
    assert tuple(inspect.signature(build_encoder).parameters) == (
        "edge_types",
        "hidden_channels",
    )


def test_gcn_predictor_reports_missing_dependency_when_pyg_unavailable():
    if pyg_available():
        pytest.skip("PyTorch Geometric is installed")
    with pytest.raises(ImportError, match="PyTorch Geometric"):
        HeteroGCNLinkPredictor(hidden_channels=8, epochs=1, learning_rate=0.01, device="cpu")


def test_build_heterodata_when_pyg_available():
    if not pyg_available():
        pytest.skip("PyTorch Geometric is not installed")
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    data, node_maps = build_heterodata(bundle)

    assert "Disease" in data.node_types
    assert ("Compound", "CtD", "Disease") in data.edge_types
    assert node_maps["Disease"]["Disease::D1"] == 0


def test_gcn_predictor_scores_candidates_when_pyg_available():
    if not pyg_available():
        pytest.skip("PyTorch Geometric is not installed")
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    task = next(
        task
        for task in build_prediction_tasks(bundle, config)
        if task.name == "compound_treats_disease:Disease::D1"
    )

    model = HeteroGCNLinkPredictor(
        hidden_channels=8,
        epochs=1,
        learning_rate=0.01,
        device="cpu",
    )
    model.fit(bundle)
    prediction = model.score(task)

    assert prediction.model_name == "gcn"
    assert set(prediction.scores).issuperset(task.candidate_ids)
