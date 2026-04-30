from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _validate_label_score_lengths(labels: list[int], scores: list[float]) -> None:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")


def rank_score_table(scores: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"candidate_id": candidate_id, "score": float(score)}
        for candidate_id, score in scores.items()
    ]
    table = pd.DataFrame(rows, columns=["candidate_id", "score"]).sort_values(
        ["score", "candidate_id"],
        ascending=[False, True],
        ignore_index=True,
    )
    table.insert(0, "rank", range(1, len(table) + 1))
    return table[["candidate_id", "rank", "score"]]


def hits_at_k(ranked: pd.DataFrame, positive_candidate_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not positive_candidate_ids:
        return 0.0
    top_k = set(ranked.nsmallest(k, "rank")["candidate_id"])
    return len(top_k & positive_candidate_ids) / len(positive_candidate_ids)


def mean_reciprocal_rank(ranked: pd.DataFrame, positive_candidate_ids: set[str]) -> float:
    if not positive_candidate_ids:
        return 0.0
    matches = ranked[ranked["candidate_id"].isin(positive_candidate_ids)]
    if matches.empty:
        return 0.0
    first_rank = int(matches["rank"].min())
    return 1.0 / first_rank


def auroc(labels: list[int], scores: list[float]) -> float:
    _validate_label_score_lengths(labels, scores)
    if len(set(labels)) < 2:
        return 0.0
    return float(roc_auc_score(labels, scores))


def auprc(labels: list[int], scores: list[float]) -> float:
    _validate_label_score_lengths(labels, scores)
    if len(set(labels)) < 2:
        return 0.0
    return float(average_precision_score(labels, scores))
