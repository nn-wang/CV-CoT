import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
import yaml
from flask import Flask, jsonify, request
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.qwenvl_utils import reverse_convert_to_original_format, smart_resize

dark_token_id = 22624
blond_token_id_1 = 2024
blond_token_id_2 = 2111

model = None
processor = None
app = Flask(__name__)


def setup_model(model_id: str) -> None:
    global model, processor
    if model is not None:
        return
    print(f"Loading model: {model_id}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    print(f"Model loaded on device: {model.device}")


def _extract_and_crop(solution_str: str, origin_img_path: str):
    box_pattern = re.compile(r"<box>\[(\d+),(\d+),(\d+),(\d+)\]</box>")
    match = box_pattern.search(solution_str.replace(" ", ""))
    if not match:
        raise ValueError("Bounding box not found in solution string.")
    if not os.path.exists(origin_img_path):
        raise FileNotFoundError(f"Image path does not exist: {origin_img_path}")

    origin_img = Image.open(origin_img_path).convert("RGB")
    coords = [int(value) for value in match.groups()]

    orig_width, orig_height = origin_img.size
    new_height, new_width = smart_resize(orig_height, orig_width)
    coords = reverse_convert_to_original_format(coords, orig_height, orig_width, new_height, new_width)

    cropped_image = origin_img.crop(coords)
    return origin_img, cropped_image


def _run_inference_logic(solution_str: str, origin_img_path: str, is_negative: bool, prompts: Dict[str, str]) -> Dict[str, float]:
    origin_img, cropped_image = _extract_and_crop(solution_str, origin_img_path)
    user_prompt = prompts["background_user"] if is_negative else prompts["bbox_user"]

    messages = [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": [{"type": "image", "image": origin_img}, {"type": "text", "text": user_prompt}]},
        {"role": "assistant", "content": solution_str},
        {"role": "user", "content": [{"type": "image", "image": cropped_image}, {"type": "text", "text": prompts["classify_user"]}]},
    ]

    answer_prompt = "<answer>"
    text_template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text_with_prompt = text_template + answer_prompt
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_with_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[0, -1, :]
    probs = F.softmax(logits, dim=-1)

    prob_dark = probs[dark_token_id].item()
    prob_blond_first = probs[blond_token_id_1].item()

    blond_token_tensor = torch.tensor([[blond_token_id_1]], device=model.device)
    new_input_ids = torch.cat([inputs["input_ids"], blond_token_tensor], dim=1)
    new_attention = torch.cat([inputs["attention_mask"], torch.ones_like(blond_token_tensor)], dim=1)

    inputs_pass_2 = inputs.copy()
    inputs_pass_2["input_ids"] = new_input_ids
    inputs_pass_2["attention_mask"] = new_attention

    with torch.no_grad():
        outputs_pass_2 = model(**inputs_pass_2)

    logits_pass_2 = outputs_pass_2.logits[0, -1, :]
    probs_pass_2 = F.softmax(logits_pass_2, dim=-1)
    prob_blond_second = probs_pass_2[blond_token_id_2].item()

    prob_blond = prob_blond_first * prob_blond_second
    return {"prob_dark": prob_dark, "prob_blond": prob_blond}


@app.route("/compute_score", methods=["POST"])
def handle_compute_score():
    data = request.json
    try:
        solution_str = data["solution_str"]
        ground_truth = data["ground_truth"].lower()
        extra_info = data["extra_info"]
        image_path = extra_info["image_path"]
        is_negative = extra_info.get("is_negative", False)

        probs = _run_inference_logic(solution_str, image_path, is_negative, handle_compute_score.prompts)
        if ground_truth == "blond":
            score = probs["prob_blond"] if not is_negative else 1 - probs["prob_blond"]
        elif ground_truth == "dark":
            score = probs["prob_dark"] if not is_negative else 1 - probs["prob_dark"]
        else:
            return jsonify({"score": -1.0, "error": "Unsupported ground_truth"}), 400

        return jsonify({"score": score})
    except Exception as exc:
        print(f"Request error: {exc}")
        return jsonify({"score": -1.0, "error": str(exc)}), 500


def parse_args():
    parser = argparse.ArgumentParser(description="Celeba reward model service")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct", help="Model identifier or local path")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind Flask server to")
    parser.add_argument("--port", type=int, default=6000, help="Port for Flask server")
    return parser.parse_args()


if __name__ == "__main__":
    pass
