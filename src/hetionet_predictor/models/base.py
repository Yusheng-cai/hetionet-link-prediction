from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from hetionet_predictor.data.schemas import GraphBundle
from hetionet_predictor.evaluation.metrics import rank_score_table
from hetionet_predictor.tasks.splits import PredictionTask


@dataclass(frozen=True)
class PredictionTable:
    model_name: str
    task_name: str
    disease_id: str
    relation_name: str
    scores: dict[str, float]
    explanations: dict[str, Any] = field(default_factory=dict)

    @property
    def ranked(self) -> pd.DataFrame:
        table = rank_score_table(self.scores)
        table.insert(0, "model", self.model_name)
        table.insert(1, "task_name", self.task_name)
        table.insert(2, "disease_id", self.disease_id)
        table.insert(3, "relation_name", self.relation_name)
        return table


class LinkPredictor(ABC):
    model_name: str

    @abstractmethod
    def fit(self, bundle: GraphBundle) -> "LinkPredictor":
        raise NotImplementedError

    @abstractmethod
    def score(self, task: PredictionTask) -> PredictionTable:
        raise NotImplementedError
