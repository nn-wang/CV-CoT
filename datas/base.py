from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptSet:
    system: str
    bbox_user: str
    classify_user: str
    background_user: Optional[str] = None


@dataclass
class ClassificationResult:
    img_id: Any
    img_filename: str
    true_label: int
    predicted_label: int
    background_type: Optional[int]
    is_correct: bool
    bbox_coords: Optional[List[int]] = None
    raw_bbox_response: Optional[str] = None
    raw_classification_response: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseTaskAdapter:
    """Dataset-specific hooks shared by two-stage and FBCD pipelines."""

    def __init__(
        self,
        *,
        name: str,
        samples_file: Path,
        prompt_file: Path,
        label_names: Dict[int, str],
        background_names: Optional[Dict[int, str]] = None,
        answer_synonyms: Optional[Dict[str, int]] = None,
        include_original_in_stage2: bool = False,
    ) -> None:
        self.name = name
        self.samples_file = samples_file
        self.prompt_file = prompt_file
        self.label_names = label_names
        self.background_names = background_names or {}
        self.include_original_in_stage2 = include_original_in_stage2

        synonyms: Dict[str, int] = {}
        for label, label_name in self.label_names.items():
            synonyms[label_name.lower()] = label
        if answer_synonyms:
            synonyms.update({k.lower(): v for k, v in answer_synonyms.items()})
        self.answer_synonyms = synonyms

        self._samples_cache: Optional[List[Dict[str, Any]]] = None
        self._prompts_cache: Optional[PromptSet] = None

    def load_samples(self, *, split_value: int = 2) -> List[Dict[str, Any]]:
        if self._samples_cache is None:
            with self.samples_file.open("r", encoding="utf-8") as f:
                self._samples_cache = json.load(f)
        return [item for item in self._samples_cache if item.get("split") == split_value]

    def load_prompts(self) -> PromptSet:
        if self._prompts_cache is None:
            with self.prompt_file.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self._prompts_cache = PromptSet(
                system=data["system"],
                bbox_user=data["bbox_user"],
                classify_user=data["classify_user"],
                background_user=data.get("background_user"),
            )
        return self._prompts_cache

    def parse_answer(self, response: str) -> Optional[int]:
        if not response:
            return None

        normalized = response.strip().lower()
        matches = re.findall(r"<answer>(.*?)</answer>", normalized, re.DOTALL)
        for match in reversed(matches):
            label = self.answer_synonyms.get(match.strip().lower())
            if label is not None:
                return label

        hits: List[int] = []
        for alias, label in self.answer_synonyms.items():
            if alias in normalized:
                hits.append(label)

        unique = set(hits)
        if len(unique) == 1:
            return unique.pop()

        logger.warning("Unable to parse classification response: %s", response)
        return None

    def parse_fbcd_prediction(self, response: str) -> Optional[int]:
        return self.parse_answer(response)

    def build_stage2_user_content(
        self,
        prompts: PromptSet,
        *,
        base64_original: Optional[str],
        base64_crop: Optional[str],
    ) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        if self.include_original_in_stage2 and base64_original:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_original}"}})
        if base64_crop:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_crop}"}})
        content.append({"type": "text", "text": prompts.classify_user})
        return content

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [r for r in results if not r.error_message and r.predicted_label >= 0]
        total = len(valid)
        correct = sum(r.is_correct for r in valid)
        accuracy = correct / total if total else 0.0
        return {
            "overall_accuracy": accuracy,
            "total_samples": total,
            "correct_predictions": correct,
        }

    def analyze_fbcd(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in records if r.get("fbcd_prediction") is not None]
        total = len(valid)
        correct = sum(1 for r in valid if r.get("is_correct"))
        accuracy = correct / total if total else 0.0
        return {
            "summary_accuracy": {
                "Overall": {
                    "accuracy": round(accuracy * 100, 2),
                    "correct": correct,
                    "total": total,
                }
            },
            "skipped_samples": len(records) - len(valid),
        }


_TASKS: Dict[str, BaseTaskAdapter] = {}


def register_task(task: BaseTaskAdapter) -> None:
    if task.name in _TASKS:
        raise ValueError(f"Duplicate task registration: {task.name}")
    _TASKS[task.name] = task


def get_task(name: str) -> BaseTaskAdapter:
    try:
        return _TASKS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown task '{name}'. Available tasks: {sorted(_TASKS)}") from exc


def list_tasks() -> List[str]:
    return sorted(_TASKS)
