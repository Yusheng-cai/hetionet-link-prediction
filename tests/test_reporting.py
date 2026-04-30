from pathlib import Path

from hetionet_predictor.models.base import PredictionTable
from hetionet_predictor.reporting.markdown import write_disease_report


def test_write_disease_report(tmp_path):
    prediction = PredictionTable(
        model_name="spectral",
        task_name="compound_treats_disease:Disease::D1",
        disease_id="Disease::D1",
        relation_name="compound_treats_disease",
        scores={"Compound::C1": 0.9, "Compound::C2": 0.4},
        explanations={"nearest_candidates": [("Compound::C1", 0.9)]},
    )

    report_path = write_disease_report(
        disease_id="Disease::D1",
        predictions=[prediction],
        output_dir=tmp_path,
        run_metadata={"config": "configs/fixture.yaml", "snapshot": "fixture"},
    )

    text = Path(report_path).read_text(encoding="utf-8")
    assert "# Disease::D1" in text
    assert "not represented as a known target edge" in text
    assert (tmp_path / "Disease__D1_rankings.csv").exists()
