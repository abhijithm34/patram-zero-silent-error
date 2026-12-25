"""Patram 1.5 (7B) model loader, targeted digit-confidence extractor, and raw baseline."""

import os
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
from PIL import Image

from .utils import parse_number

MODEL_ID = "bharatgenai/Patram1.5-7B"

BASELINE_PROMPT = (
    "What is the final grand total amount paid on this receipt? "
    "Reply with ONLY the number as printed, or reply ABSTAIN if unreadable or missing."
)


def load_patram_model(
    model_id: str = MODEL_ID,
    hf_token: Optional[str] = None,
    dtype: torch.dtype = torch.float16,
    max_memory: Optional[Dict[Any, str]] = None,
):
    """
    Loads BharatGen Patram 1.5 (7B) across available GPUs (configured for Kaggle T4 x2 by default).
    """
    from huggingface_hub import login
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    token = hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)

    if max_memory is None:
        gpu_count = torch.cuda.device_count()
        if gpu_count >= 2:
            max_memory = {0: "10GiB", 1: "10GiB", "cpu": "16GiB"}
        elif gpu_count == 1:
            max_memory = {0: "14GiB", "cpu": "16GiB"}

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs = {
        "trust_remote_code": True,
        "dtype": dtype,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, processor


def ask_patram_v2(
    model,
    processor,
    pil_image: Image.Image,
    prompt_text: str,
    max_new_tokens: int = 240,
    target_key: Optional[str] = None,
) -> Tuple[str, float, float]:
    """
    Runs Patram 1.5 with greedy decoding and extracts BOTH:
      - digit_min_prob:   lowest softmax probability among the target total's digit tokens
      - digit_min_margin: smallest (top1_prob - top2_prob) separation gap among those digits
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=text, images=[pil_image.convert("RGB")], return_tensors="pt")
    inputs = {
        k: (
            v.to(model.device, dtype=model.dtype)
            if torch.is_floating_point(v)
            else v.to(model.device)
        )
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    input_len = inputs["input_ids"].shape[1]
    gen_ids = outputs.sequences[0, input_len:].tolist()
    answer = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    all_digit_probs, all_digit_margins = [], []
    target_digit_probs, target_digit_margins = [], []
    all_valid_probs, all_valid_margins = [], []

    built_text = ""
    in_target_field = target_key is None

    for tid, step_logits in zip(gen_ids, outputs.scores):
        tok_str = processor.tokenizer.decode([tid])
        built_text += tok_str

        probs = torch.softmax(step_logits[0].float(), dim=-1)
        top2 = torch.topk(probs, k=2).values
        p1 = float(top2[0].item())
        p2 = float(top2[1].item())
        margin = max(0.0, p1 - p2)

        if not (np.isfinite(p1) and np.isfinite(margin)):
            continue

        all_valid_probs.append(p1)
        all_valid_margins.append(margin)

        if target_key is not None:
            if not in_target_field and f'"{target_key}"' in built_text:
                in_target_field = True
            elif in_target_field and ("," in tok_str or "\n" in tok_str or "}" in tok_str):
                if target_digit_probs:
                    in_target_field = False

        if any(ch.isdigit() for ch in tok_str):
            all_digit_probs.append(p1)
            all_digit_margins.append(margin)
            if in_target_field:
                target_digit_probs.append(p1)
                target_digit_margins.append(margin)

    chosen_probs = target_digit_probs or all_digit_probs or all_valid_probs or [0.0]
    chosen_margins = target_digit_margins or all_digit_margins or all_valid_margins or [0.0]

    min_prob = float(np.min(chosen_probs))
    min_margin = float(np.min(chosen_margins))

    del inputs, outputs
    return answer, min_prob, min_margin


def run_baseline_raw(model, processor, pil_image: Image.Image) -> Dict[str, Any]:
    """Fair single-pass unguarded Patram 1.5 baseline."""
    raw, prob, _ = ask_patram_v2(
        model, processor, pil_image, BASELINE_PROMPT, max_new_tokens=24, target_key=None
    )
    val = parse_number(raw)
    status = "abstain" if val is None else "accept"
    return {"status": status, "value": val, "raw": raw, "prob": prob}
