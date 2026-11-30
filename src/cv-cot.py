#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datas import get_task, list_tasks
from adaptive_alpha import load_toplogit_policy, state_from_record
from fbcd import FBCDProcessor
from utils.qwenvl_utils import reverse_convert_to_original_format, smart_resize

LOGGER = logging.getLogger("cv_cot")

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


def extract_bbox(response: str) -> Optional[List[int]]:
    if not isinstance(response, str):
        return None
    patterns = [
        r"<box>\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]\s*</box>",
        r"\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]",
        r"<box>\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*</box>",
    ]
    for pattern in patterns:
        match = re.search(pattern, response, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return [int(round(float(value))) for value in match.groups()]
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", response)
    if len(numbers) >= 4:
        return [int(round(float(value))) for value in numbers[:4]]
    return None


def normalize_bbox(bbox: List[int], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    left = max(0, min(min(x1, x2), width - 1))
    right = max(0, min(max(x1, x2), width - 1))
    top = max(0, min(min(y1, y2), height - 1))
    bottom = max(0, min(max(y1, y2), height - 1))
    if right <= left:
        right = min(width - 1, left + 1)
        left = max(0, min(left, right - 1))
    if bottom <= top:
        bottom = min(height - 1, top + 1)
        top = max(0, min(top, bottom - 1))
    return [left, top, right, bottom]


def bbox_to_crop_box(bbox: List[int], width: int, height: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    return left, top, min(width, max(left + 1, right)), min(height, max(top + 1, bottom))


def format_box(bbox: List[int]) -> str:
    return f"<box>[{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}]</box>"


def sanitize_name(text: str) -> str:
    safe_text = re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("._-")
    return safe_text or "run"


def bbox_prompt(system_prompt: str, user_prompt: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{system_prompt}<|im_end|>\n"
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def load_results_file(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def append_result(handle, record: Dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def rewrite_results(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            append_result(handle, record)


def _visible_cuda_devices() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def resolve_bbox_devices(args: argparse.Namespace) -> tuple[str | None, str | None]:
    visible_devices = _visible_cuda_devices()
    fg_device = args.fg_device
    bg_device = args.bg_device
    if fg_device is None and visible_devices:
        fg_device = visible_devices[0]
    if bg_device is None and len(visible_devices) >= 2:
        bg_device = visible_devices[1]
    elif bg_device is None and visible_devices:
        bg_device = visible_devices[0]
    return fg_device, bg_device


@contextmanager
def temporary_cuda_visible_devices(device_id: str | None):
    if device_id is None:
        yield
        return
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


class VLLMBBoxBackend:
    def __init__(
        self,
        *,
        model_path: str,
        dtype: str,
        temperature: float,
        max_new_tokens: int,
        max_model_len: int,
        gpu_memory_utilization: float,
        batch_size: int,
        visible_device: str | None,
    ) -> None:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError("vllm is required for bbox generation.") from exc

        with temporary_cuda_visible_devices(visible_device):
            self.llm = LLM(
                model=model_path,
                dtype=dtype,
                tensor_parallel_size=1,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                max_num_seqs=batch_size,
                limit_mm_per_prompt={"image": 1},
            )
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)

    def generate_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not requests:
            return []
        start_time = time.perf_counter()
        try:
            outputs = self.llm.generate(
                [request["payload"] for request in requests],
                sampling_params=self.sampling_params,
                use_tqdm=False,
            )
            elapsed = (time.perf_counter() - start_time) / len(requests)
            results: list[dict[str, Any]] = []
            for index in range(len(requests)):
                output = outputs[index] if index < len(outputs) else None
                raw_output = output.outputs[0].text if output and output.outputs else ""
                results.append(
                    {
                        "raw_output": raw_output,
                        "elapsed_seconds": elapsed,
                        "error_message": None if raw_output else "Empty bbox response",
                    }
                )
            return results
        except Exception:
            return [self._generate_one(request) for request in requests]

    def _generate_one(self, request: dict[str, Any]) -> dict[str, Any]:
        start_time = time.perf_counter()
        try:
            outputs = self.llm.generate([request["payload"]], sampling_params=self.sampling_params, use_tqdm=False)
            raw_output = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
            return {
                "raw_output": raw_output,
                "elapsed_seconds": time.perf_counter() - start_time,
                "error_message": None if raw_output else "Empty bbox response",
            }
        except Exception as exc:
            return {"raw_output": "", "elapsed_seconds": time.perf_counter() - start_time, "error_message": str(exc)}


def load_existing_crop(sample: Dict[str, Any], cropped_dir: Path) -> Optional[Dict[str, Any]]:
    img_id = sample["img_id"]
    fg_candidates = [cropped_dir / f"{img_id}_bird.jpg", cropped_dir / f"{img_id}_fg.jpg"]
    bg_path = cropped_dir / f"{img_id}_bg.jpg"
    fg_path = next((path for path in fg_candidates if path.exists()), None)
    meta_path = cropped_dir / f"{img_id}_meta.json"
    if fg_path is None or not bg_path.exists():
        return None

    updated = dict(sample)
    updated["fg_img_path"] = str(fg_path)
    updated["bg_img_path"] = str(bg_path)
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            updated["fg_bbox"] = meta.get("fg_bbox")
            updated["bg_bbox"] = meta.get("bg_bbox")
            updated["prompt_bbox_history"] = meta.get("prompt_bbox_history")
        except json.JSONDecodeError:
            pass
    return updated


def build_fbcd_query(sample: Dict[str, Any], prompts) -> List[Dict[str, Any]]:
    prompt_bbox_history = sample.get("prompt_bbox_history")
    if prompt_bbox_history is None:
        bbox = sample.get("fg_bbox", [])
        prompt_bbox_history = format_box(bbox) if bbox else "<box>[0,0,0,0]</box>"
    return [
        {"role": "system", "content": prompts.system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["img_filename"]},
                {"type": "text", "text": prompts.bbox_user},
            ],
        },
        {"role": "assistant", "content": prompt_bbox_history},
        {"role": "user", "content": [{"type": "text", "text": prompts.classify_user}]},
    ]


def prepare_batch(
    batch: list[dict[str, Any]],
    *,
    prompts,
    cropped_dir: Path,
    fg_backend: VLLMBBoxBackend,
    bg_backend: VLLMBBoxBackend,
) -> list[dict[str, Any]]:
    fg_prompt_text = bbox_prompt(prompts.system, prompts.bbox_user)
    bg_prompt_text = bbox_prompt(prompts.system, prompts.background_user)
    items: list[dict[str, Any]] = []
    fg_requests: list[dict[str, Any]] = []
    bg_requests: list[dict[str, Any]] = []

    for sample in batch:
        try:
            image = Image.open(sample["img_filename"]).convert("RGB")
        except Exception:
            continue
        item = {
            "sample": sample,
            "image": image,
            "fg_bbox_raw_output": None,
            "bg_bbox_raw_output": None,
            "fg_bbox": None,
            "bg_bbox": None,
            "bbox_elapsed_seconds": 0.0,
        }
        items.append(item)
        fg_requests.append({"item": item, "payload": {"prompt": fg_prompt_text, "multi_modal_data": {"image": image}}})
        bg_requests.append({"item": item, "payload": {"prompt": bg_prompt_text, "multi_modal_data": {"image": image}}})

    for request, result in zip(fg_requests, fg_backend.generate_batch(fg_requests)):
        item = request["item"]
        item["fg_bbox_raw_output"] = result["raw_output"]
        item["bbox_elapsed_seconds"] += result["elapsed_seconds"]
        bbox = None if result["error_message"] else extract_bbox(result["raw_output"])
        if bbox is not None:
            new_height, new_width = smart_resize(item["image"].height, item["image"].width)
            corrected = reverse_convert_to_original_format(
                bbox,
                item["image"].height,
                item["image"].width,
                new_height,
                new_width,
            )
            item["fg_bbox"] = normalize_bbox(corrected, item["image"].width, item["image"].height)
        else:
            item["error_message"] = result["error_message"] or "Failed to parse foreground bbox"

    for request, result in zip(bg_requests, bg_backend.generate_batch(bg_requests)):
        item = request["item"]
        item["bg_bbox_raw_output"] = result["raw_output"]
        item["bbox_elapsed_seconds"] += result["elapsed_seconds"]
        bbox = None if result["error_message"] else extract_bbox(result["raw_output"])
        if bbox is not None:
            new_height, new_width = smart_resize(item["image"].height, item["image"].width)
            corrected = reverse_convert_to_original_format(
                bbox,
                item["image"].height,
                item["image"].width,
                new_height,
                new_width,
            )
            item["bg_bbox"] = normalize_bbox(corrected, item["image"].width, item["image"].height)
        else:
            item["error_message"] = item.get("error_message") or result["error_message"] or "Failed to parse background bbox"

    prepared: list[dict[str, Any]] = []
    for item in items:
        try:
            if item.get("error_message"):
                continue
            img_id = item["sample"]["img_id"]
            fg_path = cropped_dir / f"{img_id}_bird.jpg"
            bg_path = cropped_dir / f"{img_id}_bg.jpg"
            item["image"].crop(bbox_to_crop_box(item["fg_bbox"], item["image"].width, item["image"].height)).save(fg_path)
            item["image"].crop(bbox_to_crop_box(item["bg_bbox"], item["image"].width, item["image"].height)).save(bg_path)
            prompt_bbox_history = format_box(item["fg_bbox"])
            (cropped_dir / f"{img_id}_meta.json").write_text(
                json.dumps(
                    {
                        "fg_bbox": item["fg_bbox"],
                        "bg_bbox": item["bg_bbox"],
                        "prompt_bbox_history": prompt_bbox_history,
                        "fg_bbox_raw_output": item["fg_bbox_raw_output"],
                        "bg_bbox_raw_output": item["bg_bbox_raw_output"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            updated = dict(item["sample"])
            updated.update(
                {
                    "fg_img_path": str(fg_path),
                    "bg_img_path": str(bg_path),
                    "fg_bbox": item["fg_bbox"],
                    "bg_bbox": item["bg_bbox"],
                    "prompt_bbox_history": prompt_bbox_history,
                    "fg_bbox_raw_output": item["fg_bbox_raw_output"],
                    "bg_bbox_raw_output": item["bg_bbox_raw_output"],
                    "bbox_elapsed_seconds": item["bbox_elapsed_seconds"],
                }
            )
            prepared.append(updated)
        finally:
            item["image"].close()
    return prepared


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CV-CoT with foreground-background contrastive decoding.")
    parser.add_argument("--exp-name", required=True, help="Experiment name for output organization.")
    parser.add_argument("--task", required=True, choices=list_tasks(), help="Dataset identifier.")
    parser.add_argument("--bbox_model_name_fg", "--fg-model-path", dest="fg_model_path", required=True)
    parser.add_argument("--bbox_model_name_bg", "--bg-model-path", dest="bg_model_path", required=True)
    parser.add_argument("--fbcd_model_name", "--vcd-model-path", dest="fbcd_model_path", required=True)
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=4)
    parser.add_argument("--skip_preprocessing", "--skip-preprocessing", dest="skip_preprocessing", action="store_true")
    parser.add_argument("--retry_null_predictions", "--retry-null-predictions", dest="retry_null_predictions", action="store_true")
    parser.add_argument("--fbcd_alpha", "--alpha", dest="fbcd_alpha", type=float, default=1.0)
    parser.add_argument("--fbcd_beta", "--beta", dest="fbcd_beta", type=float, default=0.1)
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature for bbox model generation.")
    parser.add_argument("--cd-temperature", type=float, default=0.01, help="Temperature for contrastive decoding.")
    parser.add_argument("--cd-top-p", type=float, default=1.0, help="Top-p for contrastive decoding.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--fg-device", default=None)
    parser.add_argument("--bg-device", default=None)
    parser.add_argument("--fbcd-device", default="auto")
    parser.add_argument("--policy-checkpoint", default=None, help="Optional top-logit adaptive-alpha policy checkpoint.")
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument("--policy-temperature", type=float, default=1.0)
    parser.add_argument("--sample-policy", "--sample", dest="sample_policy", action="store_true", help="Sample policy actions instead of greedy actions.")
    return parser.parse_args()


def torch_dtype(dtype_name: str):
    import torch

    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "auto": torch.bfloat16,
    }[dtype_name]


def run_fixed_fbcd(
    *,
    processor: FBCDProcessor,
    image_pairs: list[tuple[str, str]],
    queries: list[list[dict[str, Any]]],
    max_new_tokens: int,
    cd_temperature: float,
    cd_top_p: float,
) -> tuple[list[dict[str, Any]], float]:
    decode_start = time.perf_counter()
    outputs = processor.process_batch(
        image_pairs=image_pairs,
        queries=queries,
        max_new_tokens=max_new_tokens,
        return_logits=False,
        generation_kwargs={"temperature": cd_temperature, "top_p": cd_top_p},
    )
    return outputs, (time.perf_counter() - decode_start) / len(image_pairs)


def run_adaptive_fbcd(
    *,
    processor: FBCDProcessor,
    image_pairs: list[tuple[str, str]],
    queries: list[list[dict[str, Any]]],
    policy_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[float], list[int], list[dict[str, Any]], float]:
    import torch

    branch_scores = processor.score_next_token_branches(
        image_pairs=image_pairs,
        queries=queries,
        prefix_text="<answer>",
        label_texts=["landbird", "waterbird"],
        top_k=policy_bundle["top_k"],
    )
    states = [
        state_from_record(
            score,
            relative=policy_bundle["relative_state"],
            top_k=policy_bundle["top_k"],
        )
        for score in branch_scores
    ]
    with torch.no_grad():
        state_tensor = torch.tensor(states, dtype=torch.float32, device=policy_bundle["device"])
        policy_logits = policy_bundle["policy"](state_tensor)
        if args.sample_policy:
            dist = torch.distributions.Categorical(
                logits=policy_logits / max(float(args.policy_temperature), 1e-6)
            )
            action_tensor = dist.sample()
        else:
            action_tensor = torch.argmax(policy_logits, dim=-1)

    action_indices = [int(index) for index in action_tensor.detach().cpu().tolist()]
    selected_alphas = [float(policy_bundle["alpha_values"][index]) for index in action_indices]

    grouped_indices: dict[float, list[int]] = {}
    for index, alpha in enumerate(selected_alphas):
        grouped_indices.setdefault(alpha, []).append(index)

    outputs_by_index: dict[int, dict[str, Any]] = {}
    decode_start = time.perf_counter()
    for alpha, indices in grouped_indices.items():
        processor.set_decoding_params(fbcd_alpha=float(alpha), fbcd_beta=args.fbcd_beta)
        try:
            outputs = processor.process_batch(
                image_pairs=[image_pairs[index] for index in indices],
                queries=[queries[index] for index in indices],
                max_new_tokens=args.max_new_tokens,
                return_logits=False,
                generation_kwargs={"temperature": args.cd_temperature, "top_p": args.cd_top_p},
            )
            for local_index, original_index in enumerate(indices):
                outputs_by_index[original_index] = (
                    outputs[local_index] if local_index < len(outputs) else {"text": "", "error": "Missing output"}
                )
        except Exception as exc:
            for original_index in indices:
                outputs_by_index[original_index] = {"text": "", "error": str(exc)}
    decode_elapsed = (time.perf_counter() - decode_start) / len(image_pairs)
    outputs = [outputs_by_index.get(index, {"text": "", "error": "Missing output"}) for index in range(len(image_pairs))]
    return outputs, selected_alphas, action_indices, branch_scores, decode_elapsed


def main() -> None:
    logging.basicConfig(level=logging.CRITICAL)
    args = parse_args()
    adapter = get_task(args.task)
    prompts = adapter.load_prompts()
    if not prompts.background_user:
        raise ValueError("background_user prompt is required for CV-CoT FB-CD.")
    samples = adapter.load_samples()

    if args.policy_checkpoint and adapter.name != "waterbird":
        raise ValueError("The adaptive-alpha policy example currently supports the waterbird task.")
    variant_name = f"alpha-{args.fbcd_alpha:g}"
    if args.policy_checkpoint:
        policy_name = sanitize_name(Path(args.policy_checkpoint).stem)
        if Path(args.policy_checkpoint).parent.name == "train":
            policy_name = sanitize_name(Path(args.policy_checkpoint).parent.parent.name)
        variant_name = f"adaptive-{policy_name}"
    output_dir = Path("outputs") / args.exp_name / adapter.name / variant_name
    cropped_dir = output_dir / "cropped_images"
    output_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"

    records = load_results_file(results_file)
    processed_ids = {record["img_id"] for record in records if record.get("fbcd_prediction") is not None}
    if args.retry_null_predictions:
        retry_ids = {record["img_id"] for record in records if record.get("fbcd_prediction") is None}
        rewrite_results(results_file, [record for record in records if record.get("fbcd_prediction") is not None])
        samples_to_process = [sample for sample in samples if sample["img_id"] in retry_ids]
    else:
        samples_to_process = [sample for sample in samples if sample["img_id"] not in processed_ids]

    fg_device, bg_device = resolve_bbox_devices(args)
    fg_backend = None
    bg_backend = None
    if not args.skip_preprocessing:
        fg_backend = VLLMBBoxBackend(
            model_path=args.fg_model_path,
            dtype=args.dtype,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.batch_size,
            visible_device=fg_device,
        )
        bg_backend = VLLMBBoxBackend(
            model_path=args.bg_model_path,
            dtype=args.dtype,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.batch_size,
            visible_device=bg_device,
        )

    processor = FBCDProcessor(
        model_name=args.fbcd_model_path,
        device=args.fbcd_device,
        torch_dtype=torch_dtype(args.dtype),
        max_batch_size=args.batch_size,
        fbcd_alpha=args.fbcd_alpha,
        fbcd_beta=args.fbcd_beta,
    )
    policy_bundle = None
    if args.policy_checkpoint:
        policy_bundle = load_toplogit_policy(args.policy_checkpoint, args.policy_device)
        print("Loaded adaptive alpha policy model.", flush=True)

    with results_file.open("a", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(samples_to_process), args.batch_size), desc="CV-CoT FB-CD"):
            batch = samples_to_process[start : start + args.batch_size]
            if args.skip_preprocessing:
                prepared = [loaded for sample in batch if (loaded := load_existing_crop(sample, cropped_dir))]
            else:
                prepared = prepare_batch(
                    batch,
                    prompts=prompts,
                    cropped_dir=cropped_dir,
                    fg_backend=fg_backend,
                    bg_backend=bg_backend,
                )
            if not prepared:
                continue

            image_pairs = [(item["fg_img_path"], item["bg_img_path"]) for item in prepared]
            queries = [build_fbcd_query(item, prompts) for item in prepared]
            selected_alphas = [args.fbcd_alpha for _ in prepared]
            action_indices = [None for _ in prepared]
            branch_scores = [{} for _ in prepared]
            try:
                if policy_bundle:
                    outputs, selected_alphas, action_indices, branch_scores, decode_elapsed = run_adaptive_fbcd(
                        processor=processor,
                        image_pairs=image_pairs,
                        queries=queries,
                        policy_bundle=policy_bundle,
                        args=args,
                    )
                else:
                    outputs, decode_elapsed = run_fixed_fbcd(
                        processor=processor,
                        image_pairs=image_pairs,
                        queries=queries,
                        max_new_tokens=args.max_new_tokens,
                        cd_temperature=args.cd_temperature,
                        cd_top_p=args.cd_top_p,
                    )
            except Exception as exc:
                outputs = [{"text": "", "error": str(exc)} for _ in prepared]
                decode_elapsed = None

            for index, (sample, result) in enumerate(zip(prepared, outputs)):
                text = result.get("text", "")
                label_id = adapter.parse_fbcd_prediction(text)
                label_name = adapter.label_names.get(label_id) if label_id is not None else None
                if adapter.name == "imagenet100":
                    append_result(
                        handle,
                        {
                            "img_id": sample["img_id"],
                            "y": sample["y"],
                            "prediction": label_name,
                            "is_correct": (label_id == sample["y"]) if label_id is not None else None,
                        },
                    )
                    continue
                append_result(
                    handle,
                    {
                        "img_id": sample["img_id"],
                        "y": sample["y"],
                        "place": sample.get("place"),
                        "group": f"{adapter.label_names.get(sample['y'])}_{adapter.background_names.get(sample.get('place'), sample.get('place'))}",
                        "fbcd_prediction": label_name,
                        "is_correct": (label_id == sample["y"]) if label_id is not None else None,
                    },
                )

    final_results = load_results_file(results_file)
    analysis = adapter.analyze_fbcd(final_results)
    if adapter.name != "imagenet100":
        analysis.update(
            {
                "task": adapter.name,
                "exp_name": args.exp_name,
                "fg_model": args.fg_model_path,
                "bg_model": args.bg_model_path,
                "fbcd_model": args.fbcd_model_path,
                "alpha": args.fbcd_alpha,
                "beta": args.fbcd_beta,
                "policy_checkpoint": args.policy_checkpoint,
                "policy_alpha_values": policy_bundle["alpha_values"] if policy_bundle else None,
                "policy_top_k": policy_bundle["top_k"] if policy_bundle else None,
                "policy_relative_state": policy_bundle["relative_state"] if policy_bundle else None,
                "prompts": {
                    "system": prompts.system,
                    "bbox_user": prompts.bbox_user,
                    "background_user": prompts.background_user,
                    "classify_user": prompts.classify_user,
                },
            }
        )
    report_path = output_dir / "performance_report.json"
    report_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
