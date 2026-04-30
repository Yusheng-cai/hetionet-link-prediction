from pathlib import Path

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges


def test_build_prediction_tasks_resolves_positive_edges():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))

    tasks = build_prediction_tasks(bundle, config)

    task_names = {task.name for task in tasks}
    assert "compound_treats_disease:Disease::D1" in task_names
    d1_ctd = next(task for task in tasks if task.name == "compound_treats_disease:Disease::D1")
    assert d1_ctd.positive_edge_ids == {0}
    assert "Compound::C3" in d1_ctd.candidate_ids


def test_split_target_edges_removes_held_out_edges_from_training_graph():
    bundle = load_hetionet_json(Path("data/fixtures/tiny_hetionet.json"))
    config = load_config(Path("configs/fixture.yaml"))
    tasks = build_prediction_tasks(bundle, config)

    split = split_target_edges(bundle, tasks, validation_fraction=0.0, test_fraction=1.0, seed=13)

    held_out = set(split.test_edge_ids)
    training_edge_ids = {edge.edge_id for edge in split.training_bundle.edges}
    assert held_out
    assert held_out.isdisjoint(training_edge_ids)
