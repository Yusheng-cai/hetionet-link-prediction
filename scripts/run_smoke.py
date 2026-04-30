from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hetionet_predictor.config import load_config
from hetionet_predictor.data.hetionet_io import load_hetionet_json
from hetionet_predictor.models.node2vec import Node2VecLinkPredictor
from hetionet_predictor.models.spectral import SpectralLinkPredictor
from hetionet_predictor.reporting.markdown import write_disease_report
from hetionet_predictor.tasks.splits import build_prediction_tasks, split_target_edges

SMOKE_TASK_NAME = "compound_treats_disease:Disease::D1"


def run_smoke(output_dir: Path | None = None) -> dict[str, object]:
    config_path = ROOT / "configs/fixture.yaml"
    fixture_path = ROOT / "data/fixtures/tiny_hetionet.json"
    config = load_config(config_path)
    bundle = load_hetionet_json(fixture_path)
    tasks = build_prediction_tasks(bundle, config)
    split = split_target_edges(
        bundle,
        tasks,
        validation_fraction=0.0,
        test_fraction=0.0,
        seed=config.random_seed,
    )
    task = _find_task(tasks, SMOKE_TASK_NAME)

    spectral_params = dict(config.models.get("spectral", {}))
    node2vec_params = dict(config.models.get("node2vec", {}))
    predictions = [
        SpectralLinkPredictor(
            dimensions=int(spectral_params.get("dimensions", 16)),
        )
        .fit(split.training_bundle)
        .score(task),
        Node2VecLinkPredictor(
            dimensions=int(node2vec_params["dimensions"]),
            walk_length=int(node2vec_params["walk_length"]),
            walks_per_node=int(node2vec_params["walks_per_node"]),
            window=int(node2vec_params["window"]),
            p=float(node2vec_params["p"]),
            q=float(node2vec_params["q"]),
            epochs=int(node2vec_params["epochs"]),
            seed=config.random_seed,
        )
        .fit(split.training_bundle)
        .score(task),
    ]

    report_dir = output_dir or _default_report_dir(config.outputs.get("reports_dir", "reports"))
    report_path = write_disease_report(
        disease_id=task.disease_id,
        predictions=predictions,
        output_dir=report_dir,
        run_metadata={
            "config": "configs/fixture.yaml",
            "graph": "data/fixtures/tiny_hetionet.json",
            "task": task.name,
            "validation_fraction": 0.0,
            "test_fraction": 0.0,
            "random_seed": config.random_seed,
        },
    )
    ranking_path = _ranking_path_for_report(report_path)
    return {
        "report_path": report_path,
        "ranking_path": ranking_path,
        "ranking_rows": _count_csv_rows(ranking_path),
    }


def main() -> None:
    outputs = run_smoke()
    print(f"Report: {outputs['report_path']}")
    print(f"Ranking CSV: {outputs['ranking_path']}")
    print(f"Ranking rows: {outputs['ranking_rows']}")


def _find_task(tasks: tuple[Any, ...], name: str) -> Any:
    for task in tasks:
        if task.name == name:
            return task
    raise KeyError(f"Smoke task not found: {name}")


def _ranking_path_for_report(report_path: Path) -> Path:
    return report_path.with_name(f"{report_path.stem}_rankings.csv")


def _default_report_dir(configured_reports_dir: object) -> Path:
    reports_dir = Path(str(configured_reports_dir))
    if not reports_dir.is_absolute():
        reports_dir = ROOT / reports_dir
    return reports_dir / "smoke"


def _count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


if __name__ == "__main__":
    main()
