from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .base import BaseTaskAdapter, ClassificationResult, register_task

LOGGER = logging.getLogger(__name__)

LABEL_TO_NAME: Dict[int, str] = {
    0: "climbing",
    1: "diving",
    2: "fishing",
    3: "pole vaulting",
    4: "racing",
    5: "throwing",
}

PLACE_TO_NAME: Dict[int, str] = {
    0: "train",
    1: "test",
}


class BarTask(BaseTaskAdapter):
    def __init__(self) -> None:
        base_dir = Path(__file__).parent
        super().__init__(
            name="bar",
            samples_file=base_dir / "samples_data_bar.json",
            prompt_file=base_dir.parent / "prompts" / "bar.yaml",
            label_names=LABEL_TO_NAME,
            background_names=PLACE_TO_NAME,
        )
        self._category_pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

    def parse_answer(self, response: str) -> Optional[int]:
        if not response:
            return None
        lowered = response.lower()
        matches = self._category_pattern.findall(lowered)
        for match in reversed(matches):
            label = self.answer_synonyms.get(match.strip())
            if label is not None:
                return label

        hits: List[int] = []
        for alias, label in self.answer_synonyms.items():
            if alias in lowered:
                hits.append(label)

        unique = set(hits)
        if len(unique) == 1:
            return unique.pop()

        if len(unique) > 1:
            LOGGER.warning("Ambiguous classification result: %s", response)
        else:
            LOGGER.warning("No classification keyword found in response: %s", response)
        return None

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [r for r in results if not r.error_message and r.predicted_label >= 0]
        if not valid:
            return {}

        stats: Dict[str, Dict[str, int]] = {}
        for label_name in LABEL_TO_NAME.values():
            for place_name in PLACE_TO_NAME.values():
                stats[f"{label_name}_{place_name}"] = {"total": 0, "correct": 0}

        for result in valid:
            label_name = LABEL_TO_NAME.get(result.true_label)
            place_name = PLACE_TO_NAME.get(result.background_type)
            if label_name is None or place_name is None:
                continue
            key = f"{label_name}_{place_name}"
            stats[key]["total"] += 1
            if result.is_correct:
                stats[key]["correct"] += 1

        category_accuracy = {
            key: counts["correct"] / counts["total"] if counts["total"] else 0.0
            for key, counts in stats.items()
        }
        populated = {k: v for k, v in category_accuracy.items() if stats[k]["total"]}

        best = {"group_name": None, "accuracy": 0.0}
        worst = {"group_name": None, "accuracy": 0.0}
        if populated:
            best_group = max(populated, key=populated.get)
            worst_group = min(populated, key=populated.get)
            best = {"group_name": best_group, "accuracy": populated[best_group]}
            worst = {"group_name": worst_group, "accuracy": populated[worst_group]}

        total = len(valid)
        correct = sum(r.is_correct for r in valid)
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "max_group_accuracy": best,
            "min_group_accuracy": worst,
            "category_accuracies": category_accuracy,
            "category_counts": stats,
        }

    def analyze_fbcd(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in records if r.get("is_correct") is not None]
        if not valid:
            return {}

        stats: Dict[str, Dict[str, int]] = {}
        for label_name in LABEL_TO_NAME.values():
            for place_name in PLACE_TO_NAME.values():
                stats[f"{label_name}_{place_name}"] = {"total": 0, "correct": 0}

        for row in valid:
            label_name = LABEL_TO_NAME.get(row.get("y"))
            place_name = PLACE_TO_NAME.get(row.get("place"))
            if label_name is None or place_name is None:
                continue
            key = f"{label_name}_{place_name}"
            stats[key]["total"] += 1
            if row.get("is_correct"):
                stats[key]["correct"] += 1

        category_accuracy = {
            key: counts["correct"] / counts["total"] if counts["total"] else 0.0
            for key, counts in stats.items()
        }
        populated = {k: v for k, v in category_accuracy.items() if stats[k]["total"]}
        best = {"group_name": None, "accuracy": 0.0}
        worst = {"group_name": None, "accuracy": 0.0}
        if populated:
            best_group = max(populated, key=populated.get)
            worst_group = min(populated, key=populated.get)
            best = {"group_name": best_group, "accuracy": populated[best_group]}
            worst = {"group_name": worst_group, "accuracy": populated[worst_group]}

        total = len(valid)
        correct = sum(1 for r in valid if r.get("is_correct"))
        return {
            "overall_accuracy": correct / total if total else 0.0,
            "total_samples": total,
            "correct_predictions": correct,
            "max_group_accuracy": best,
            "min_group_accuracy": worst,
            "category_accuracies": category_accuracy,
            "category_counts": stats,
        }


register_task(BarTask())
