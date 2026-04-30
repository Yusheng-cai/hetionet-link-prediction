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
    config_path = path.resolve()
    base_dir = _config_base_dir(config_path)
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise _invalid(path, f"YAML parse error: {exc}") from exc

    raw = _require_mapping(path, loaded, "root")
    data = _require_mapping(path, _required(path, raw, "data"), "data")
    splits = _require_mapping(path, _required(path, raw, "splits"), "splits")
    target_relation_items = _require_sequence(
        path,
        _required(path, raw, "target_relations"),
        "target_relations",
    )
    target_relations = tuple(
        _parse_target_relation(path, index, item)
        for index, item in enumerate(target_relation_items)
    )
    return ProjectConfig(
        random_seed=_as_int(path, "random_seed", _required(path, raw, "random_seed")),
        data=DataConfig(
            raw_dir=_resolve_path(base_dir, _required(path, data, "data.raw_dir")),
            processed_dir=_resolve_path(base_dir, _required(path, data, "data.processed_dir")),
            github_json_bz2=_resolve_path(
                base_dir,
                _required(path, data, "data.github_json_bz2"),
            ),
            extracted_json=_resolve_path(
                base_dir,
                _required(path, data, "data.extracted_json"),
            ),
            processed_bundle=_resolve_path(
                base_dir,
                _required(path, data, "data.processed_bundle"),
            ),
        ),
        disease_panel=tuple(
            str(item)
            for item in _require_sequence(
                path,
                _required(path, raw, "disease_panel"),
                "disease_panel",
            )
        ),
        target_relations=target_relations,
        splits=SplitConfig(
            validation_fraction=_as_float(
                path,
                "splits.validation_fraction",
                _required(path, splits, "splits.validation_fraction"),
            ),
            test_fraction=_as_float(
                path,
                "splits.test_fraction",
                _required(path, splits, "splits.test_fraction"),
            ),
            minimum_edges_per_disease_relation=_as_int(
                path,
                "splits.minimum_edges_per_disease_relation",
                _required(path, splits, "splits.minimum_edges_per_disease_relation"),
            ),
            negatives_per_positive=_as_int(
                path,
                "splits.negatives_per_positive",
                _required(path, splits, "splits.negatives_per_positive"),
            ),
        ),
        models=dict(_require_mapping(path, _required(path, raw, "models"), "models")),
        outputs=_parse_outputs(
            base_dir,
            _require_mapping(path, _required(path, raw, "outputs"), "outputs"),
        ),
    )


def _parse_target_relation(
    path: Path,
    index: int,
    item: object,
) -> TargetRelationConfig:
    field = f"target_relations[{index}]"
    relation = _require_mapping(path, item, field)
    name = str(_required(path, relation, f"{field}.name"))
    kind = str(_required(path, relation, f"{field}.kind"))
    candidate_type = str(_required(path, relation, f"{field}.candidate_type"))
    direction = str(_required(path, relation, f"{field}.direction"))
    try:
        return TargetRelationConfig(
            name=name,
            kind=kind,
            candidate_type=candidate_type,
            direction=direction,
        )
    except ValueError as exc:
        raise _invalid(path, f"{field}.direction {exc}") from exc


def _config_base_dir(config_path: Path) -> Path:
    if config_path.parent.name == "configs":
        return config_path.parent.parent
    return config_path.parent


def _resolve_path(base_dir: Path, value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _parse_outputs(base_dir: Path, outputs: dict[str, Any]) -> dict[str, Any]:
    parsed = dict(outputs)
    for key, value in outputs.items():
        if key.endswith("_dir"):
            parsed[key] = _resolve_path(base_dir, value)
    return parsed


def _required(path: Path, mapping: dict[str, Any], field: str) -> Any:
    key = field.rsplit(".", maxsplit=1)[-1]
    if key not in mapping:
        raise _invalid(path, f"missing required field {field}")
    return mapping[key]


def _require_mapping(path: Path, value: object, field: str) -> dict[str, Any]:
    if value is None:
        raise _invalid(path, "empty YAML" if field == "root" else f"{field} must be a mapping")
    if not isinstance(value, dict):
        raise _invalid(path, f"{field} must be a mapping")
    return value


def _require_sequence(path: Path, value: object, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise _invalid(path, f"{field} must be a list")
    return value


def _as_int(path: Path, field: str, value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(path, f"{field} must be an integer") from exc


def _as_float(path: Path, field: str, value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise _invalid(path, f"{field} must be a number") from exc


def _invalid(path: Path, message: str) -> ValueError:
    return ValueError(f"Invalid config {path}: {message}")
