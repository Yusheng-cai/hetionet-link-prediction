import pandas as pd
import pytest

from hetionet_predictor.evaluation.metrics import (
    auprc,
    auroc,
    hits_at_k,
    mean_reciprocal_rank,
    rank_score_table,
)


def test_rank_score_table_orders_descending_scores():
    scores = {"A": 0.2, "B": 0.9, "C": 0.5}
    table = rank_score_table(scores)

    assert list(table["candidate_id"]) == ["B", "C", "A"]
    assert list(table["rank"]) == [1, 2, 3]


def test_rank_score_table_orders_tied_scores_by_candidate_id():
    scores = {"C": 0.5, "A": 0.5, "B": 0.9}
    table = rank_score_table(scores)

    assert list(table["candidate_id"]) == ["B", "A", "C"]
    assert list(table["rank"]) == [1, 2, 3]


def test_hits_and_mrr():
    ranked = pd.DataFrame(
        [
            {"candidate_id": "B", "rank": 1, "score": 0.9},
            {"candidate_id": "C", "rank": 2, "score": 0.5},
            {"candidate_id": "A", "rank": 3, "score": 0.2},
        ]
    )

    assert hits_at_k(ranked, {"A"}, 2) == 0.0
    assert hits_at_k(ranked, {"A"}, 3) == 1.0
    assert mean_reciprocal_rank(ranked, {"A"}) == pytest.approx(1 / 3)


def test_rank_score_table_handles_empty_scores():
    table = rank_score_table({})

    assert list(table.columns) == ["candidate_id", "rank", "score"]
    assert table.empty


def test_hits_at_k_rejects_non_positive_k():
    ranked = pd.DataFrame(
        [{"candidate_id": "A", "rank": 1, "score": 0.9}]
    )

    with pytest.raises(ValueError, match="k must be positive"):
        hits_at_k(ranked, {"A"}, 0)


def test_auroc_scores_mixed_labels():
    assert auroc([0, 1, 0, 1], [0.1, 0.4, 0.8, 0.7]) == pytest.approx(0.5)


def test_auprc_scores_mixed_labels():
    assert auprc([0, 1, 0, 1], [0.1, 0.4, 0.8, 0.7]) == pytest.approx(7 / 12)


def test_auroc_returns_zero_for_one_class_labels():
    assert auroc([1, 1, 1], [0.9, 0.8, 0.7]) == 0.0


def test_auprc_returns_zero_for_one_class_labels():
    assert auprc([0, 0, 0], [0.3, 0.2, 0.1]) == 0.0


def test_auroc_rejects_mismatched_label_and_score_lengths():
    with pytest.raises(ValueError, match="labels and scores must have the same length"):
        auroc([1], [0.9, 0.8])


def test_auprc_rejects_mismatched_label_and_score_lengths():
    with pytest.raises(ValueError, match="labels and scores must have the same length"):
        auprc([0], [0.1, 0.2])
