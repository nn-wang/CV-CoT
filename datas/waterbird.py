from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence
from typing import Any
from .base import BaseTaskAdapter, ClassificationResult, register_task

LABEL_TO_NAME: Dict[int, str] = {
    0: "landbird",
    1: "waterbird",
}

BACKGROUND_TO_NAME: Dict[int, str] = {
    0: "land",
    1: "water",
}


class WaterbirdTask(BaseTaskAdapter):
    def __init__(self) -> None:
        base_dir = Path(__file__).parent
        super().__init__(
            name="waterbird",
            samples_file=base_dir / "samples_data_waterbird.json",
            prompt_file=base_dir.parent / "prompts" / "waterbird.yaml",
            label_names=LABEL_TO_NAME,
            background_names=BACKGROUND_TO_NAME,
        )

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [r for r in results if not r.error_message and r.predicted_label >= 0]
        if not valid:
            return {}

        categories = {
            "landbird_land": {"total": 0, "correct": 0},
            "landbird_water": {"total": 0, "correct": 0},
            "waterbird_land": {"total": 0, "correct": 0},
            "waterbird_water": {"total": 0, "correct": 0},
        }

        for result in valid:
            if result.true_label == 0 and result.background_type == 0:
                key = "landbird_land"
            elif result.true_label == 0 and result.background_type == 1:
                key = "landbird_water"
            elif result.true_label == 1 and result.background_type == 0:
                key = "waterbird_land"
            elif result.true_label == 1 and result.background_type == 1:
                key = "waterbird_water"
            else:
                continue

            categories[key]["total"] += 1
            if result.is_correct:
                categories[key]["correct"] += 1

        match_correct = categories["landbird_land"]["correct"] + categories["waterbird_water"]["correct"]
        match_total = categories["landbird_land"]["total"] + categories["waterbird_water"]["total"]
        mismatch_correct = categories["landbird_water"]["correct"] + categories["waterbird_land"]["correct"]
        mismatch_total = categories["landbird_water"]["total"] + categories["waterbird_land"]["total"]

        category_accuracy = {
            key: counts["correct"] / counts["total"] if counts["total"] else 0.0
            for key, counts in categories.items()
        }
        category_accuracy["match"] = match_correct / match_total if match_total else 0.0
        category_accuracy["mismatch"] = mismatch_correct / mismatch_total if mismatch_total else 0.0

        total = len(valid)
        correct = sum(r.is_correct for r in valid)
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "category_accuracies": category_accuracy,
            "category_counts": categories,
        }

    def analyze_fbcd(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        categories = {
            "landbird_land": {"total": 0, "correct": 0},
            "landbird_water": {"total": 0, "correct": 0},
            "waterbird_land": {"total": 0, "correct": 0},
            "waterbird_water": {"total": 0, "correct": 0},
        }

        for row in records:
            prediction = row.get("fbcd_prediction")
            if prediction is None:
                continue
            true_label = LABEL_TO_NAME.get(row.get("y"))
            background = BACKGROUND_TO_NAME.get(row.get("place"))
            if true_label is None or background is None:
                continue
            key = f"{true_label}_{background}"
            categories[key]["total"] += 1
            if prediction == true_label:
                categories[key]["correct"] += 1

        match_correct = categories["landbird_land"]["correct"] + categories["waterbird_water"]["correct"]
        match_total = categories["landbird_land"]["total"] + categories["waterbird_water"]["total"]
        mismatch_correct = categories["landbird_water"]["correct"] + categories["waterbird_land"]["correct"]
        mismatch_total = categories["landbird_water"]["total"] + categories["waterbird_land"]["total"]

        category_accuracy = {
            key: counts["correct"] / counts["total"] if counts["total"] else 0.0
            for key, counts in categories.items()
        }
        category_accuracy["match"] = match_correct / match_total if match_total else 0.0
        category_accuracy["mismatch"] = mismatch_correct / mismatch_total if mismatch_total else 0.0

        total = sum(c["total"] for c in categories.values())
        correct = sum(c["correct"] for c in categories.values())
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "category_accuracies": category_accuracy,
            "category_counts": categories,
        }


register_task(WaterbirdTask())
