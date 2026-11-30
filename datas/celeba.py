from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

from .base import BaseTaskAdapter, ClassificationResult, register_task

LABEL_TO_NAME: Dict[int, str] = {
    0: "dark",
    1: "blond",
}

BACKGROUND_TO_NAME: Dict[int, str] = {
    0: "male",
    1: "female",
}


class CelebaTask(BaseTaskAdapter):
    def __init__(self) -> None:
        base_dir = Path(__file__).parent
        super().__init__(
            name="celeba",
            samples_file=base_dir / "samples_data_celeba.json",
            prompt_file=base_dir.parent / "prompts" / "celeba.yaml",
            label_names=LABEL_TO_NAME,
            background_names=BACKGROUND_TO_NAME,
            include_original_in_stage2=True,
        )

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [r for r in results if not r.error_message and r.predicted_label >= 0]
        if not valid:
            return {}

        categories = {
            "dark_male": {"total": 0, "correct": 0},
            "dark_female": {"total": 0, "correct": 0},
            "blond_male": {"total": 0, "correct": 0},
            "blond_female": {"total": 0, "correct": 0},
        }

        for result in valid:
            if result.true_label == 0 and result.background_type == 0:
                key = "dark_male"
            elif result.true_label == 0 and result.background_type == 1:
                key = "dark_female"
            elif result.true_label == 1 and result.background_type == 0:
                key = "blond_male"
            elif result.true_label == 1 and result.background_type == 1:
                key = "blond_female"
            else:
                continue

            categories[key]["total"] += 1
            if result.is_correct:
                categories[key]["correct"] += 1

        match_total = categories["dark_male"]["total"] + categories["blond_female"]["total"]
        match_correct = categories["dark_male"]["correct"] + categories["blond_female"]["correct"]
        mismatch_total = categories["dark_female"]["total"] + categories["blond_male"]["total"]
        mismatch_correct = categories["dark_female"]["correct"] + categories["blond_male"]["correct"]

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
            "dark_male": {"total": 0, "correct": 0},
            "dark_female": {"total": 0, "correct": 0},
            "blond_male": {"total": 0, "correct": 0},
            "blond_female": {"total": 0, "correct": 0},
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

        match_total = categories["dark_male"]["total"] + categories["blond_female"]["total"]
        match_correct = categories["dark_male"]["correct"] + categories["blond_female"]["correct"]
        mismatch_total = categories["dark_female"]["total"] + categories["blond_male"]["total"]
        mismatch_correct = categories["dark_female"]["correct"] + categories["blond_male"]["correct"]

        category_accuracy = {
            key: counts["correct"] / counts["total"] if counts["total"] else 0.0
            for key, counts in categories.items()
        }
        category_accuracy["match"] = match_correct / match_total if match_total else 0.0
        category_accuracy["mismatch"] = mismatch_correct / mismatch_total if mismatch_total else 0.0

        total = sum(counts["total"] for counts in categories.values())
        correct = sum(counts["correct"] for counts in categories.values())
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "category_accuracies": category_accuracy,
            "category_counts": categories,
        }


register_task(CelebaTask())
