from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .base import BaseTaskAdapter, ClassificationResult, PromptSet, register_task

CLASS_NAMES = [
    "bonnet, poke bonnet",
    "green mamba",
    "langur",
    "Doberman, Doberman pinscher",
    "gyromitra",
    "Saluki, gazelle hound",
    "vacuum, vacuum cleaner",
    "window screen",
    "cocktail shaker",
    "garden spider, Aranea diademata",
    "garter snake, grass snake",
    "carbonara",
    "pineapple, ananas",
    "computer keyboard, keypad",
    "tripod",
    "komondor",
    "American lobster, Northern lobster, Maine lobster, Homarus americanus",
    "bannister, banister, balustrade, balusters, handrail",
    "honeycomb",
    "tile roof",
    "papillon",
    "boathouse",
    "stinkhorn, carrion fungus",
    "jean, blue jean, denim",
    "Chihuahua",
    "Chesapeake Bay retriever",
    "robin, American robin, Turdus migratorius",
    "tub, vat",
    "Great Dane",
    "rotisserie",
    "bottlecap",
    "throne",
    "little blue heron, Egretta caerulea",
    "rock crab, Cancer irroratus",
    "Rottweiler",
    "lorikeet",
    "Gila monster, Heloderma suspectum",
    "head cabbage",
    "car wheel",
    "coyote, prairie wolf, brush wolf, Canis latrans",
    "moped",
    "milk can",
    "mixing bowl",
    "toy terrier",
    "chocolate sauce, chocolate syrup",
    "rocking chair, rocker",
    "wing",
    "park bench",
    "ambulance",
    "football helmet",
    "leafhopper",
    "cauliflower",
    "pirate, pirate ship",
    "purse",
    "hare",
    "lampshade, lamp shade",
    "fiddler crab",
    "standard poodle",
    "Shih-Tzu",
    "pedestal, plinth, footstall",
    "gibbon, Hylobates lar",
    "safety pin",
    "English foxhound",
    "chime, bell, gong",
    "American Staffordshire terrier, Staffordshire terrier, American pit bull terrier, pit bull terrier",
    "bassinet",
    "wild boar, boar, Sus scrofa",
    "theater curtain, theatre curtain",
    "dung beetle",
    "hognose snake, puff adder, sand viper",
    "Mexican hairless",
    "mortarboard",
    "Walker hound, Walker foxhound",
    "red fox, Vulpes vulpes",
    "modem",
    "slide rule, slipstick",
    "walking stick, walkingstick, stick insect",
    "cinema, movie theater, movie theatre, movie house, picture palace",
    "meerkat, mierkat",
    "kuvasz",
    "obelisk",
    "harmonica, mouth organ, harp, mouth harp",
    "sarong",
    "mousetrap",
    "hard disc, hard disk, fixed disk",
    "American coot, marsh hen, mud hen, water hen, Fulica americana",
    "reel",
    "pickup, pickup truck",
    "iron, smoothing iron",
    "tabby, tabby cat",
    "ski mask",
    "vizsla, Hungarian pointer",
    "laptop, laptop computer",
    "stretcher",
    "Dutch oven",
    "African hunting dog, hyena dog, Cape hunting dog, Lycaon pictus",
    "boxer",
    "gasmask, respirator, gas helmet",
    "goose",
    "borzoi, Russian wolfhound",
]

LABEL_TO_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def normalize_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def build_alias_map() -> Dict[str, int]:
    aliases: Dict[str, int] = {}
    for label_id, label_name in LABEL_TO_NAME.items():
        for alias in [label_name] + [part.strip() for part in label_name.split(",")]:
            normalized = normalize_label(alias)
            if normalized:
                aliases.setdefault(normalized, label_id)
    return aliases


class ImageNet100Task(BaseTaskAdapter):
    def __init__(self) -> None:
        base_dir = Path(__file__).parent
        super().__init__(
            name="imagenet100",
            samples_file=base_dir / "samples_data_imagenet100.json",
            prompt_file=base_dir.parent / "prompts" / "imagenet100.yaml",
            label_names=LABEL_TO_NAME,
            answer_synonyms=build_alias_map(),
        )
        self.dataset_name = os.environ.get("CV_COT_IMAGENET100_DATASET", "clane9/imagenet-100")
        self.dataset_split = os.environ.get("CV_COT_IMAGENET100_SPLIT", "validation")

    def load_samples(self, *, split_value: int = 2) -> List[Dict[str, Any]]:
        if self._samples_cache is not None:
            return self._samples_cache

        from datasets import load_dataset

        dataset = load_dataset(self.dataset_name, split=self.dataset_split)
        root_dir = Path(__file__).resolve().parents[1]
        cache_dir = root_dir / "datasets" / "imagenet100_hf_cache" / self.dataset_split
        cache_dir.mkdir(parents=True, exist_ok=True)

        samples: List[Dict[str, Any]] = []
        for index, row in enumerate(dataset):
            image_path = cache_dir / f"{index}.jpg"
            if not image_path.exists():
                image = row["image"].convert("RGB")
                image.save(image_path, quality=95)
            samples.append(
                {
                    "img_id": str(index),
                    "img_filename": str(image_path.relative_to(root_dir)),
                    "y": int(row["label"]),
                    "split": split_value,
                }
            )
        self._samples_cache = samples
        return samples

    def load_prompts(self) -> PromptSet:
        prompts = super().load_prompts()
        class_list = "\n".join(f"{index + 1}. {name}" for index, name in enumerate(CLASS_NAMES))
        return PromptSet(
            system=f"{prompts.system}\n\nCategory List:\n{class_list}",
            bbox_user=prompts.bbox_user,
            classify_user=f"{prompts.classify_user}\n\nCategory List:\n{class_list}",
            background_user=prompts.background_user,
        )

    def parse_answer(self, response: str) -> Optional[int]:
        if not response:
            return None
        normalized = response.strip().lower()
        matches = re.findall(r"<answer>(.*?)</answer>", normalized, re.DOTALL)
        candidates = [match.strip() for match in reversed(matches)] + [normalized]
        for candidate in candidates:
            normalized_candidate = normalize_label(candidate)
            if normalized_candidate in self.answer_synonyms:
                return self.answer_synonyms[normalized_candidate]
            padded = f" {normalized_candidate} "
            hits = {
                label_id
                for alias, label_id in self.answer_synonyms.items()
                if f" {alias} " in padded
            }
            if len(hits) == 1:
                return hits.pop()
        return None

    def analyze_two_stage(self, results: Sequence[ClassificationResult]) -> Dict[str, Any]:
        valid = [result for result in results if not result.error_message and result.predicted_label >= 0]
        total = len(valid)
        correct = sum(result.is_correct for result in valid)
        return {"avg_accuracy": correct / total if total else 0.0}

    def analyze_fbcd(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [record for record in records if record.get("prediction") is not None]
        total = len(valid)
        correct = sum(1 for record in valid if record.get("is_correct"))
        return {"avg_accuracy": correct / total if total else 0.0}


register_task(ImageNet100Task())
