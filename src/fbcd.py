"""
Foreground-background Contrastive Decoding (FBCD) Core Implementation based on VCD.
"""

import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Tuple, Dict, Union, Optional
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import logging
import copy

logger = logging.getLogger(__name__)


def _images_before_text(content: List[Dict]) -> List[Dict]:
    images = [item for item in content if item.get("type") == "image"]
    others = [item for item in content if item.get("type") != "image"]
    return images + others


def _query_with_last_user_image(query: List[Dict], image: Image.Image) -> List[Dict]:
    messages = copy.deepcopy(query)
    for message in messages:
        if message.get("role") == "user" and isinstance(message.get("content"), list):
            message["content"] = _images_before_text(message["content"])
    if messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), list):
        raise ValueError("The final query message must be a user message with list content.")
    messages[-1]["content"].insert(0, {"type": "image", "image": image})
    messages[-1]["content"] = _images_before_text(messages[-1]["content"])
    return messages


class FBCDProcessor:
    """
    Processor for Foreground-background Contrastive Decoding (FBCD)
    """
    
    def __init__(
        self,
        model_name: str = "models/base-vl",
        device: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_batch_size: int = 8,
        # FBCD hyperparameters
        fbcd_alpha: float = 1.0,
        fbcd_beta: float = 0.1,
    ):
        """
        Initialize the processor.
        
        Args:
            model_name: Model name or path.
            device: Device to load model on.
            torch_dtype: Torch dtype for model.
            max_batch_size: Maximum batch size for processing.
            fbcd_alpha: Contrastive strength for FBCD.
            fbcd_beta: Plausibility threshold for FBCD.
        """
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_batch_size = max_batch_size
        
        # Decode-time tuning knobs
        self.fbcd_alpha = fbcd_alpha
        self.fbcd_beta = fbcd_beta

        # Lazy-load model assets
        self._model = None
        self._processor = None
        self._is_loaded = False
        
    def load_model(self) -> None:
        """Load the model and processor."""
        if self._is_loaded:
            return
        
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=self.torch_dtype,
            device_map=self.device,
            attn_implementation="flash_attention_2",
        )
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        
        self._is_loaded = True
    
    @property
    def model(self):
        if not self._is_loaded: self.load_model()
        return self._model
    
    @property
    def processor(self):
        if not self._is_loaded: self.load_model()
        return self._processor

    @property
    def model_device(self):
        if not self._is_loaded:
            self.load_model()
        if self.device != "auto":
            return torch.device(self.device)
        return self.model.device

    def _build_messages_with_images(
        self,
        images: List[Image.Image],
        queries: Union[List[str], List[List[Dict]]],
    ) -> List[List[Dict]]:
        if isinstance(queries[0], str):
            return [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": query},
                        ],
                    }
                ]
                for image, query in zip(images, queries)
            ]
        if isinstance(queries[0], list) and queries[0][-1]["role"] == "user":
            messages: List[List[Dict]] = []
            for image, query in zip(images, queries):
                messages.append(_query_with_last_user_image(query, image))
            return messages
        raise TypeError("queries must be strings or chat message lists.")

    def _prepare_branch_inputs(self, messages: List[List[Dict]]) -> Dict[str, torch.Tensor]:
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        texts = [
            self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            for message in messages
        ]
        image_inputs, _ = process_vision_info(messages)
        return self.processor(text=texts, images=image_inputs, padding=True, return_tensors="pt").to(self.model_device)

    def _resolve_prefix_continuation_token_ids(
        self,
        prefix_text: str,
        label_texts: List[str],
    ) -> tuple[List[int], List[int], List[str]]:
        prefix_ids = self.processor.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        if not prefix_ids:
            raise ValueError(f"Prefix text produced no tokens: {prefix_text!r}")
        continuation_token_ids: List[int] = []
        continuation_token_texts: List[str] = []
        for label_text in label_texts:
            full_ids = self.processor.tokenizer(prefix_text + label_text, add_special_tokens=False)["input_ids"]
            if len(full_ids) <= len(prefix_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(f"Label text is not a valid continuation: {label_text!r}")
            token_id = int(full_ids[len(prefix_ids)])
            continuation_token_ids.append(token_id)
            continuation_token_texts.append(self.processor.tokenizer.decode([token_id]))
        return prefix_ids, continuation_token_ids, continuation_token_texts

    def _score_next_token_after_prefix(
        self,
        branch_inputs: Dict[str, torch.Tensor],
        prefix_ids: List[int],
        class_token_ids: List[int],
        top_k: int,
    ) -> Dict[str, torch.Tensor]:
        input_ids = branch_inputs["input_ids"]
        attention_mask = branch_inputs["attention_mask"]
        model_inputs = {k: v for k, v in branch_inputs.items() if k not in {"input_ids", "attention_mask"}}
        batch_size = input_ids.shape[0]
        prefix_padded_length = input_ids.shape[1]
        device = self.model_device
        prefix_tensor = torch.tensor(prefix_ids, device=device, dtype=input_ids.dtype)
        prefix_batch = prefix_tensor.unsqueeze(0).expand(batch_size, -1)
        scoring_input_ids = torch.cat([input_ids, prefix_batch], dim=1)
        scoring_attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(batch_size, len(prefix_ids), device=device, dtype=attention_mask.dtype),
            ],
            dim=1,
        )
        with torch.no_grad():
            outputs = self.model(input_ids=scoring_input_ids, attention_mask=scoring_attention_mask, **model_inputs)
            next_token_logits = outputs.logits[:, prefix_padded_length + len(prefix_ids) - 1, :].float()
            class_token_tensor = torch.tensor(class_token_ids, device=device, dtype=torch.long)
            class_logits = next_token_logits.index_select(dim=-1, index=class_token_tensor)
            next_token_probs = F.softmax(next_token_logits, dim=-1)
            top_vocab_logits, top_vocab_token_ids = torch.topk(
                next_token_logits,
                k=min(int(top_k), next_token_logits.shape[-1]),
                dim=-1,
            )
        return {
            "next_token_logits": next_token_logits,
            "class_logits": class_logits,
            "class_binary_probs": F.softmax(class_logits, dim=-1),
            "class_vocab_probs": next_token_probs.index_select(dim=-1, index=class_token_tensor),
            "max_vocab_probs": next_token_probs.max(dim=-1)[0],
            "top_vocab_logits": top_vocab_logits,
            "top_vocab_token_ids": top_vocab_token_ids,
        }

    def score_next_token_branches(
        self,
        image_pairs: List[Tuple[Union[str, Image.Image], Union[str, Image.Image]]],
        queries: Union[List[str], List[List[Dict]]],
        *,
        prefix_text: str,
        label_texts: List[str],
        top_k: int = 10,
    ) -> List[Dict]:
        if len(image_pairs) != len(queries):
            raise ValueError("Number of image pairs must match number of queries")
        prefix_ids, class_token_ids, class_token_texts = self._resolve_prefix_continuation_token_ids(
            prefix_text,
            label_texts,
        )
        results: List[Dict] = []
        for start in range(0, len(image_pairs), self.max_batch_size):
            batch_pairs = image_pairs[start : start + self.max_batch_size]
            batch_queries = queries[start : start + self.max_batch_size]
            original_images = [
                Image.open(pair[0]).convert("RGB") if isinstance(pair[0], str) else pair[0]
                for pair in batch_pairs
            ]
            reference_images = [
                Image.open(pair[1]).convert("RGB") if isinstance(pair[1], str) else pair[1]
                for pair in batch_pairs
            ]
            try:
                messages_orig = self._build_messages_with_images(original_images, batch_queries)
                messages_ref = self._build_messages_with_images(reference_images, batch_queries)
                inputs_orig = self._prepare_branch_inputs(messages_orig)
                inputs_ref = self._prepare_branch_inputs(messages_ref)
                fg_outputs = self._score_next_token_after_prefix(inputs_orig, prefix_ids, class_token_ids, top_k)
                bg_outputs = self._score_next_token_after_prefix(inputs_ref, prefix_ids, class_token_ids, top_k)

                for idx in range(len(batch_pairs)):
                    fg_top_ids = [int(value) for value in fg_outputs["top_vocab_token_ids"][idx].detach().cpu().tolist()]
                    bg_top_ids = [int(value) for value in bg_outputs["top_vocab_token_ids"][idx].detach().cpu().tolist()]
                    fg_top1_id = fg_top_ids[0]
                    bg_top1_id = bg_top_ids[0]
                    fg_next_logits = fg_outputs["next_token_logits"][idx]
                    bg_next_logits = bg_outputs["next_token_logits"][idx]
                    results.append(
                        {
                            "prefix_text": prefix_text,
                            "label_texts": list(label_texts),
                            "label_first_token_ids": list(class_token_ids),
                            "label_first_token_texts": list(class_token_texts),
                            "fg_logits": fg_outputs["class_logits"][idx].detach().cpu().tolist(),
                            "bg_logits": bg_outputs["class_logits"][idx].detach().cpu().tolist(),
                            "fg_scores": fg_outputs["class_logits"][idx].detach().cpu().tolist(),
                            "bg_scores": bg_outputs["class_logits"][idx].detach().cpu().tolist(),
                            "fg_probs": fg_outputs["class_binary_probs"][idx].detach().cpu().tolist(),
                            "bg_probs": bg_outputs["class_binary_probs"][idx].detach().cpu().tolist(),
                            "fg_vocab_probs": fg_outputs["class_vocab_probs"][idx].detach().cpu().tolist(),
                            "bg_vocab_probs": bg_outputs["class_vocab_probs"][idx].detach().cpu().tolist(),
                            "fg_max_vocab_prob": float(fg_outputs["max_vocab_probs"][idx].detach().cpu().item()),
                            "bg_max_vocab_prob": float(bg_outputs["max_vocab_probs"][idx].detach().cpu().item()),
                            "fg_topk_token_ids": fg_top_ids,
                            "bg_topk_token_ids": bg_top_ids,
                            "fg_topk_token_texts": [
                                self.processor.tokenizer.decode([token_id]) for token_id in fg_top_ids
                            ],
                            "bg_topk_token_texts": [
                                self.processor.tokenizer.decode([token_id]) for token_id in bg_top_ids
                            ],
                            "fg_topk_logits": fg_outputs["top_vocab_logits"][idx].detach().cpu().tolist(),
                            "bg_topk_logits": bg_outputs["top_vocab_logits"][idx].detach().cpu().tolist(),
                            "top1_cross_logits_2x2": [
                                [
                                    float(fg_next_logits[fg_top1_id].detach().cpu().item()),
                                    float(fg_next_logits[bg_top1_id].detach().cpu().item()),
                                ],
                                [
                                    float(bg_next_logits[fg_top1_id].detach().cpu().item()),
                                    float(bg_next_logits[bg_top1_id].detach().cpu().item()),
                                ],
                            ],
                        }
                    )
            finally:
                for image in original_images + reference_images:
                    if isinstance(image, Image.Image):
                        image.close()
        return results
    
    def visual_contrastive_decoding(
        self,
        logits_original: torch.Tensor,
        logits_reference: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply Visual Contrastive Decoding (VCD) to logits.
        """
        # Contrast logits via alpha weighting
        contrastive_logits = (1 + self.fbcd_alpha) * logits_original - self.fbcd_alpha * logits_reference
        
        if self.fbcd_beta > 0:
            # Mask tokens falling below the beta threshold
            original_probs = F.softmax(logits_original, dim=-1)
            max_prob = torch.max(original_probs, dim=-1, keepdim=True)[0]
            
            threshold = self.fbcd_beta * max_prob
            plausible_mask = original_probs >= threshold
            
            contrastive_logits = contrastive_logits.masked_fill(~plausible_mask, float('-inf'))
        
        return contrastive_logits
    
    def process(
        self,
        original_image: Union[str, Image.Image],
        reference_image: Union[str, Image.Image],
        query: Union[str,List[Dict]],
        max_new_tokens: int = 128,
        return_logits: bool = True,
        generation_kwargs: Optional[Dict] = None,
        return_max_logits: bool = False,
        return_probs: bool = False
    ) -> Dict:
        # Convert string paths to PIL images if needed
        if isinstance(original_image, str): original_image = Image.open(original_image).convert('RGB')
        if isinstance(reference_image, str): reference_image = Image.open(reference_image).convert('RGB')
        
    
        result = self._process(
            original_image, reference_image, query, max_new_tokens, return_logits, return_max_logits, return_probs, generation_kwargs or {}
        )

        return result
    
    def _process(
        self,
        original_image: Image.Image,
        reference_image: Image.Image,
        query: Union[str,List[Dict]],
        max_new_tokens: int,
        return_logits: bool,
        return_max_logits: bool,
        return_probs: bool,
        generation_kwargs: Dict
    ) -> Dict:
        """
        Process two images independently and then apply the selected decoding strategy.
        """
        if isinstance(query,str):
            messages_orig = [{"role": "user", "content": [{"type": "image", "image": original_image}, {"type": "text", "text": query}]}]
            messages_ref = [{"role": "user", "content": [{"type": "image", "image": reference_image}, {"type": "text", "text": query}]}]
        elif isinstance(query,List) and query[-1]['role']=="user":
            messages_orig = _query_with_last_user_image(query, original_image)
            messages_ref = _query_with_last_user_image(query, reference_image)
        text = self.processor.apply_chat_template(messages_orig, tokenize=False, add_generation_prompt=True)
        
        # Process original image
        image_inputs_orig, _ = process_vision_info(messages_orig)
        inputs_orig = self.processor(text=[text], images=image_inputs_orig, padding=True, return_tensors="pt").to(self.model.device)
        
        # Process reference image
        image_inputs_ref, _ = process_vision_info(messages_ref)
        inputs_ref = self.processor(text=[text], images=image_inputs_ref, padding=True, return_tensors="pt").to(self.model.device)
        
        return self._generate(
            inputs_orig, inputs_ref, max_new_tokens, return_logits, return_max_logits, return_probs, generation_kwargs
        )
    
    def _generate(
        self,
        inputs_original: Dict,
        inputs_reference: Dict,
        max_new_tokens: int,
        return_logits: bool,
        return_max_logits: bool,
        return_probs: bool,
        generation_kwargs: Dict
    ) -> Dict:
        """Generate using the decoding strategy (VCD)."""
        input_ids_orig = inputs_original.input_ids
        input_ids_ref = inputs_reference.input_ids
        
        current_input_ids = input_ids_orig
        current_attention_mask = inputs_original.attention_mask
        
        model_inputs_orig = {k: v for k, v in inputs_original.items() if k not in ['input_ids', 'attention_mask']}
        model_inputs_ref = {k: v for k, v in inputs_reference.items() if k not in ['input_ids', 'attention_mask']}
        
        generated_tokens = []
        all_logits = [] if return_logits else None
        all_max_logits = [] if return_max_logits else None
        all_probs = [] if return_probs else None
        
        do_sample = generation_kwargs.get('do_sample', True)
        temperature = generation_kwargs.get('temperature', 1.0)
        top_p = generation_kwargs.get('top_p', 1.0)
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Fetch logits for both original and reference views
                outputs_orig = self.model(input_ids=current_input_ids, attention_mask=current_attention_mask, **model_inputs_orig)
                logits_orig = outputs_orig.logits[:, -1, :]
                
                ref_len_diff = current_input_ids.shape[1] - input_ids_orig.shape[1]
                ref_input_ids = torch.cat([input_ids_ref, current_input_ids[:, -ref_len_diff:]], dim=1) if ref_len_diff > 0 else input_ids_ref
                ref_attention_mask = torch.ones_like(ref_input_ids)
                
                outputs_ref = self.model(input_ids=ref_input_ids, attention_mask=ref_attention_mask, **model_inputs_ref)
                logits_ref = outputs_ref.logits[:, -1, :]
                
                
                final_scores = self.visual_contrastive_decoding(logits_orig, logits_ref)
                
                
                # Cache optional tensors if requested
                if return_logits: all_logits.append(final_scores.cpu().clone())
                if return_max_logits: all_max_logits.append(torch.max(final_scores, dim=-1, keepdim=True)[0].cpu().clone())
                if return_probs: all_probs.append(F.softmax(final_scores, dim=-1).cpu().clone())
                
                # Draw the next token
                if do_sample:
                    final_scores = final_scores / temperature
                    if top_p < 1.0:
                        sorted_scores, sorted_indices = torch.sort(final_scores, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_scores, dim=-1), dim=-1)
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        final_scores = final_scores.masked_fill(indices_to_remove, float('-inf'))
                    
                    # Normalize scores before multinomial sampling
                    probs = F.softmax(final_scores, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(final_scores, dim=-1, keepdim=True)
                
                if next_token.item() == self.processor.tokenizer.eos_token_id:
                    break
                
                generated_tokens.append(next_token.item())
                
                # Append the sampled token to the running context
                current_input_ids = torch.cat([current_input_ids, next_token], dim=-1)
                current_attention_mask = F.pad(current_attention_mask, (0, 1), 'constant', 1)

        # Assemble final text and optional tensors
        generated_text = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True) if generated_tokens else ""
        result = {"text": generated_text}
        if return_logits and all_logits: result["logits"] = torch.stack(all_logits, dim=1)
        if return_max_logits and all_max_logits: result["max_logits"] = torch.stack(all_max_logits, dim=1)
        if return_probs and all_probs: result["probs"] = torch.stack(all_probs, dim=1)
        
        return result
    
    def process_batch(
        self,
        image_pairs: List[Tuple[Union[str, Image.Image], Union[str, Image.Image]]],
        queries: Union[List[str],List[List[Dict]]],
        max_new_tokens: int = 128,
        return_logits: bool = True,
        generation_kwargs: Optional[Dict] = None,
        return_max_logits: bool = False,
        return_probs: bool = False,
    ) -> List[Dict]:
        if len(image_pairs) != len(queries): raise ValueError("Number of image pairs must match number of queries")
        results = []
        for i in range(0, len(image_pairs), self.max_batch_size):
            batch_pairs = image_pairs[i:i + self.max_batch_size]
            batch_queries = queries[i:i + self.max_batch_size]
            
            for (orig_img, ref_img), query in zip(batch_pairs, batch_queries):
                try:
                    result = self.process(
                        orig_img, ref_img, query, max_new_tokens, return_logits, generation_kwargs,return_max_logits=return_max_logits, return_probs=return_probs
                    )
                    results.append(result)
                except Exception as e:
                    results.append({"text": "", "error": str(e)})
        return results
    
    def set_decoding_params(
        self,
        fbcd_alpha: Optional[float] = None,
        fbcd_beta: Optional[float] = None
    ) -> None:
        """
        Update decoding strategy and parameters dynamically.
        """
        
        if fbcd_alpha is not None: self.fbcd_alpha = fbcd_alpha
        if fbcd_beta is not None: self.fbcd_beta = fbcd_beta
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model and current decoding settings."""
        if not self._is_loaded:
            return {"loaded": False}
        
        return {
            "loaded": True,
            "model_name": self.model_name,
            "device": str(self.model.device),
            "max_batch_size": self.max_batch_size,
            "fbcd_params": {"alpha": self.fbcd_alpha, "beta": self.fbcd_beta},
        }
