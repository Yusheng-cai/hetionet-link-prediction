from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_DIRECTIONS = {"candidate_to_disease", "disease_to_candidate"}


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    github_json_bz2: Path
    extracted_json: Path
    processed_bundle: Path


@dataclass(frozen=True)
class TargetRelationConfig:
    name: str
    kind: str
    candidate_type: str
    direction: str

    def __post_init__(self) -> None:
        if self.direction not in VALID_DIRECTIONS:
            valid = ", ".join(sorted(VALID_DIRECTIONS))
            raise ValueError(f"direction must be one of: {valid}")


@dataclass(frozen=True)
class SplitConfig:
    validation_fraction: float
    test_fraction: float
    minimum_edges_per_disease_relation: int
    negatives_per_positive: int


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int
    data: DataConfig
    disease_panel: tuple[str, ...]
    target_relations: tuple[TargetRelationConfig, ...]
    splits: SplitConfig
    models: dict[str, Any]
    outputs: dict[str, Any]


def load_config(path: Path) -> ProjectConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    target_relations = tuple(
        TargetRelationConfig(
            name=str(item["name"]),
            kind=str(item["kind"]),
            candidate_type=str(item["candidate_type"]),
            direction=str(item["direction"]),
        )
        for item in raw["target_relations"]
    )
    data = raw["data"]
    splits = raw["splits"]
    return ProjectConfig(
        random_seed=int(raw["random_seed"]),
        data=DataConfig(
            raw_dir=Path(data["raw_dir"]),
            processed_dir=Path(data["processed_dir"]),
            github_json_bz2=Path(data["github_json_bz2"]),
            extracted_json=Path(data["extracted_json"]),
            processed_bundle=Path(data["processed_bundle"]),
        ),
        disease_panel=tuple(str(item) for item in raw["disease_panel"]),
        target_relations=target_relations,
        splits=SplitConfig(
            validation_fraction=float(splits["validation_fraction"]),
            test_fraction=float(splits["test_fraction"]),
            minimum_edges_per_disease_relation=int(
                splits["minimum_edges_per_disease_relation"]
            ),
            negatives_per_positive=int(splits["negatives_per_positive"]),
        ),
        models=dict(raw["models"]),
        outputs=dict(raw["outputs"]),
    )
