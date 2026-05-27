from __future__ import annotations

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = "google/gemma-2-2b-it"


def load_env_file(path: str = "~/.env", override: bool = False) -> None:
    """Load key=value pairs from a local env file into os.environ."""
    env_path = os.path.expanduser(path)
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if not key:
                continue
            if key in os.environ and not override:
                continue
            os.environ[key] = value


def load_gemma_model(
    model_id: str = DEFAULT_MODEL_ID,
    device_map: str | dict[str, int | str] | None = "auto",
    use_flash_attention_2: bool = False,
) -> AutoModelForCausalLM:
    """Load Gemma 2 2B model in bfloat16 with optional device mapping."""
    load_env_file()
    torch_dtype = torch.bfloat16
    model_kwargs: dict[str, object] = {
        "torch_dtype": torch_dtype,
        "device_map": device_map,
    }
    if use_flash_attention_2:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.eval()
    return model


def load_gemma_tokenizer(model_id: str = DEFAULT_MODEL_ID) -> AutoTokenizer:
    """Load Gemma tokenizer with sane defaults."""
    load_env_file()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
