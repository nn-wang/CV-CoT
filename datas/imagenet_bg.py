from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Sequence

from .base import BaseTaskAdapter, ClassificationResult, register_task

CLASS_NAMES = [
    "dog",
    "bird",
    "wheeled vehicle",
    "reptile",
    "carnivore",
    "insect",
    "musical instrument",
    "primate",
    "fish",
]

LABEL_TO_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}


class ImagenetBGTask(BaseTaskAdapter):
    def __init__(self) -> None:
        base_dir = Path(__file__).parent
        super().__init__(
            name="imagenet_bg",
            samples_file=base_dir / "samples_data_imagenet_bg.json",
            prompt_file=base_dir.parent / "prompts" / "imagenet_bg.yaml",
            label_names=LABEL_TO_NAME,
        )

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [r for r in results if not r.error_message and r.predicted_label >= 0]
        if not valid:
            return {}

        categories = {
            "origin": {"total": 0, "correct": 0},
            "mix_same": {"total": 0, "correct": 0},
            "mix_rand": {"total": 0, "correct": 0},
        }

        for result in valid:
            if result.true_label == result.background_type:
                key = "mix_same" if len(str(result.img_id)) > 20 else "origin"
            else:
                key = "mix_rand"
            categories[key]["total"] += 1
            if result.is_correct:
                categories[key]["correct"] += 1

        total = len(valid)
        correct = sum(r.is_correct for r in valid)
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "category_accuracies": {
                key: counts["correct"] / counts["total"] if counts["total"] else 0.0
                for key, counts in categories.items()
            },
            "category_counts": categories,
        }

    def analyze_fbcd(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        summary = {
            "match": {"correct": 0, "total": 0},
            "mismatch": {"correct": 0, "total": 0},
            "overall": {"correct": 0, "total": 0},
        }
        per_class_match = defaultdict(lambda: {"correct": 0, "total": 0})
        per_class_mismatch = defaultdict(lambda: {"correct": 0, "total": 0})

        for row in records:
            prediction = row.get("fbcd_prediction")
            if prediction is None:
                continue
            true_name = LABEL_TO_NAME.get(row.get("y"))
            if true_name is None:
                continue

            is_correct = prediction == true_name
            summary["overall"]["total"] += 1
            if is_correct:
                summary["overall"]["correct"] += 1

            key = "match" if row.get("y") == row.get("place") else "mismatch"
            summary[key]["total"] += 1
            if is_correct:
                summary[key]["correct"] += 1

            target = per_class_match if key == "match" else per_class_mismatch
            target[true_name]["total"] += 1
            if is_correct:
                target[true_name]["correct"] += 1

        def _format(acc_dict: Dict[str, Any]) -> Dict[str, Any]:
            return {
                group: {
                    "accuracy": (vals["correct"] / vals["total"]) if vals["total"] else 0.0,
                    "correct": vals["correct"],
                    "total": vals["total"],
                }
                for group, vals in acc_dict.items()
            }

        per_class = {
            "match": _format(per_class_match),
            "mismatch": _format(per_class_mismatch),
        }
        summary_accuracy = _format(summary)

        return {
            "summary_accuracy": summary_accuracy,
            "per_class_accuracy": per_class,
        }


register_task(ImagenetBGTask())
