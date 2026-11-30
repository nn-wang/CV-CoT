#!/usr/bin/env python3
"""
Unified preprocessing script for CelebA and Waterbird datasets.
Generates foreground (fg) and background (bg) parquet files for VERL training.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import datasets
import yaml
from verl.utils.hdfs_io import copy


TASK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "celeba": {
        "dataset_name": "celeba",
        "class_names": ["dark", "blond"],
        "split_mapping": {0: "train", 1: "validation", 2: "test"},
        "prompt_file": Path("prompts/celeba.yaml"),
        "supports_sampling": True,
    },
    "waterbird": {
        "dataset_name": "waterbird",
        "class_names": ["landbird", "waterbird"],
        "split_mapping": {0: "train", 1: "validation", 2: "test"},
        "prompt_file": Path("prompts/waterbird.yaml"),
        "supports_sampling": True,
    },
}


def _resolve_image_path(image_dir: str, image_path: str) -> str:
    if not image_path:
        return ""
    if os.path.isabs(image_path):
        return image_path
    return os.path.join(image_dir, image_path)


def _read_image_bytes(image_path: str) -> bytes:
    if not image_path or not os.path.isfile(image_path):
        return b""
    try:
        with open(image_path, "rb") as handle:
            return handle.read()
    except OSError:
        return b""


def load_items(json_file: str, split_mapping: Dict[int, str]) -> Dict[str, List[Dict[str, Any]]]:
    with open(json_file, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    splits = {name: [] for name in split_mapping.values()}
    for item in data:
        split_idx = item.get("split", 0)
        split_name = split_mapping.get(split_idx, "train")
        splits.setdefault(split_name, []).append(item)
    return splits


def stratified_sample(
    items: List[Dict[str, Any]],
    *,
    ratio: Optional[int],
    seed: int,
) -> List[Dict[str, Any]]:
    if not items:
        return []

    grouped: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        y = item.get("y", 0)
        place = item.get("place", 0)
        grouped[(y, place)].append(item)

    random.seed(seed)
    samples: List[Dict[str, Any]] = []

    if ratio is None or ratio <= 0:
        return items

    for group in grouped.values():
        k = max(1, len(group) // ratio)
        samples.extend(random.sample(group, k=min(k, len(group))))
    return samples


def shuffle_items(items: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    shuffled = items.copy()
    rng.shuffle(shuffled)
    return shuffled


def build_sample(
    *,
    base_item: Dict[str, Any],
    config: Dict[str, Any],
    prompts: Dict[str, str],
    prompt_key: str,
    is_negative: bool,
    image_dir: str,
) -> Dict[str, Any]:
    class_names = config["class_names"]
    class_idx = base_item.get("y", 0)
    class_name = class_names[class_idx] if class_idx < len(class_names) else class_names[0]
    img_rel_path = base_item.get("img_filename", "")
    resolved_path = _resolve_image_path(image_dir, img_rel_path)
    images_field = []
    if resolved_path:
        images_field = [{"bytes": _read_image_bytes(resolved_path), "path": img_rel_path}]

    idx = base_item.get("img_id", 0)
    split_idx = base_item.get("split", 0)
    place = base_item.get("place", 0)

    return {
        "data_source": config["dataset_name"],
        "prompt": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": prompts[prompt_key]},
        ],
        "images": images_field,
        "ability": "image_classification",
        "reward_model": {"style": "rule", "ground_truth": class_name},
        "extra_info": {
            "idx": idx,
            "split": split_idx,
            "class_name": class_name,
            "image_path": resolved_path or img_rel_path,
            "interaction_kwargs": {
                "name": config["dataset_name"],
                "img_path": resolved_path or img_rel_path,
                "ground_truth": class_name,
            },
            "is_negative": is_negative,
            "place": place,
            "y": class_idx,
        },
    }


def save_parquet(view_data: Dict[str, List[Dict[str, Any]]], output_root: Path, view_name: str) -> None:
    target_dir = output_root / view_name
    target_dir.mkdir(parents=True, exist_ok=True)

    for split_name, samples in view_data.items():
        ds = datasets.Dataset.from_list(samples)
        out_path = target_dir / f"{split_name}.parquet"
        ds.to_parquet(out_path)
        print(f"[{view_name}] Saved {split_name} ({len(samples)} samples) to {out_path}")


def load_prompts(config: Dict[str, Any]) -> Dict[str, str]:
    prompt_path = config["prompt_file"]
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with prompt_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    required_keys = ["system", "bbox_user", "background_user"]
    for key in required_keys:
        if key not in data:
            raise KeyError(f"Prompt file {prompt_path} missing '{key}' entry")
    return {
        "system": data["system"],
        "fg_prompt": data["bbox_user"],
        "bg_prompt": data["background_user"],
    }


def resolve_default_json(task: str) -> Path:
    path = Path("datas") / f"samples_data_{task}.json"
    if not path.exists():
        raise FileNotFoundError(f"Default JSON file not found for task {task}: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess datasets for VERL.")
    parser.add_argument("--task", required=True, choices=TASK_CONFIGS.keys(), help="Dataset to process")
    parser.add_argument("--json-file", default=None, help="Path to JSON metadata file")
    parser.add_argument("--image-dir", default="", help="Base directory for relative image paths")
    parser.add_argument("--output-dir", default=None, help="Directory to store parquet files")
    parser.add_argument("--hdfs-dir", default=None, help="Optional HDFS directory to copy results to")
    parser.add_argument("--shuffle", action="store_true", default=True, help="Shuffle samples within each split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and shuffling")
    parser.add_argument("--sampling-ratio", type=int, default=None, help="Stratified sampling ratio for training split")
    args = parser.parse_args()

    config = TASK_CONFIGS[args.task]

    json_path = Path(args.json_file) if args.json_file else resolve_default_json(args.task)
    output_root_param = Path(args.output_dir) if args.output_dir else Path("datas") / "preprocess" / args.task
    split_mapping = config["split_mapping"]

    split_items = load_items(str(json_path), split_mapping)
    if args.sampling_ratio:
        if not config.get("supports_sampling"):
            raise ValueError(f"Task {args.task} does not support sampling.")
        split_items["train"] = stratified_sample(
            split_items.get("train", []),
            ratio=args.sampling_ratio,
            seed=args.seed,
        )

    if args.shuffle:
        for split_name, items in split_items.items():
            split_items[split_name] = shuffle_items(items, args.seed)

    prompts = load_prompts(config)

    dataset_views = {
        "fg": {split: [] for split in split_items},
        "bg": {split: [] for split in split_items},
    }
    for split_name, items in split_items.items():
        for item in items:
            fg_sample = build_sample(
                base_item=item,
                config=config,
                prompts=prompts,
                prompt_key="fg_prompt",
                is_negative=False,
                image_dir=args.image_dir,
            )
            bg_sample = build_sample(
                base_item=item,
                config=config,
                prompts=prompts,
                prompt_key="bg_prompt",
                is_negative=True,
                image_dir=args.image_dir,
            )
            dataset_views["fg"][split_name].append(fg_sample)
            dataset_views["bg"][split_name].append(bg_sample)

    output_root = output_root_param
    save_parquet(dataset_views["fg"], output_root, "fg")
    save_parquet(dataset_views["bg"], output_root, "bg")

    if args.hdfs_dir:
        copy(src=str(output_root), dst=args.hdfs_dir)
        print(f"Copied parquet files to HDFS: {args.hdfs_dir}")


if __name__ == "__main__":
    main()
