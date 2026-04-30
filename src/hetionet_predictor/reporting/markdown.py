from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hetionet_predictor.models.base import PredictionTable


def write_disease_report(
    disease_id: str,
    predictions: list[PredictionTable],
    output_dir: Path,
    run_metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = disease_id.replace(":", "_").replace("/", "_")
    report_path = output_dir / f"{safe_name}.md"
    ranking_path = output_dir / f"{safe_name}_rankings.csv"
    ranking_table = _combined_rankings(predictions)
    ranking_table.to_csv(ranking_path, index=False)
    report_path.write_text(
        _render_markdown(disease_id, predictions, ranking_path.name, run_metadata),
        encoding="utf-8",
    )
    return report_path


def _combined_rankings(predictions: list[PredictionTable]) -> pd.DataFrame:
    if not predictions:
        return pd.DataFrame(
            columns=[
                "model",
                "task_name",
                "disease_id",
                "relation_name",
                "candidate_id",
                "rank",
                "score",
            ]
        )
    return pd.concat(
        [prediction.ranked for prediction in predictions],
        ignore_index=True,
    )


def _render_markdown(
    disease_id: str,
    predictions: list[PredictionTable],
    ranking_file: str,
    run_metadata: dict[str, Any],
) -> str:
    lines = [
        f"# {disease_id}",
        "",
        "Candidates in this report are described as not represented as a known target edge in this Hetionet snapshot unless they appear as held-out positives or known training edges.",
        "",
        "## Run Metadata",
        "",
    ]
    for key, value in sorted(run_metadata.items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Ranking Export",
            "",
            f"- `{ranking_file}`",
            "",
            "## Model Summaries",
            "",
        ]
    )
    for prediction in predictions:
        lines.extend(
            [
                f"### {prediction.model_name}: {prediction.relation_name}",
                "",
                "| Rank | Candidate | Score |",
                "| ---: | --- | ---: |",
            ]
        )
        for row in prediction.ranked.head(10).itertuples(index=False):
            lines.append(f"| {row.rank} | `{row.candidate_id}` | {row.score:.6f} |")
        nearest = prediction.explanations.get("nearest_candidates", [])
        if nearest:
            lines.extend(["", "Nearest candidate context:"])
            for candidate_id, score in nearest[:5]:
                lines.append(f"- `{candidate_id}`: {score:.6f}")
        lines.append("")
    return "\n".join(lines)
