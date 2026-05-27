from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
from transformers import PreTrainedTokenizer


GEMMA_CHAT_USER_PREFIX = "<start_of_turn>user\n"
GEMMA_CHAT_MODEL_PREFIX = "<start_of_turn>model\n"
GEMMA_CHAT_TURN_END = "<end_of_turn>\n"


@dataclass(frozen=True)
class TokenizedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def format_gemma_chat(prompt: str, answer: str | None = None) -> str:
    """Format a single-turn Gemma 2 chat prompt with optional answer."""
    chat = f"{GEMMA_CHAT_USER_PREFIX}{prompt}{GEMMA_CHAT_TURN_END}{GEMMA_CHAT_MODEL_PREFIX}"
    if answer is not None:
        chat += f"{answer}{GEMMA_CHAT_TURN_END}"
    return chat


def apply_completion_only_mask(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
) -> torch.Tensor:
    """Mask labels before the model turn so only completions contribute to loss."""
    model_token_ids = tokenizer.encode(GEMMA_CHAT_MODEL_PREFIX, add_special_tokens=False)
    if not model_token_ids:
        return labels

    marker = torch.tensor(model_token_ids, device=input_ids.device)
    marker_len = marker.numel()
    batch_size = input_ids.size(0)

    for i in range(batch_size):
        seq = input_ids[i]
        found_index = None
        for j in range(0, seq.numel() - marker_len + 1):
            if torch.equal(seq[j : j + marker_len], marker):
                found_index = j + marker_len
                break
        if found_index is None:
            labels[i, :] = -100
        else:
            labels[i, :found_index] = -100
    return labels


def tokenize_gsm8k_chat(
    tokenizer: PreTrainedTokenizer,
    prompts: Sequence[str],
    answers: Sequence[str],
    max_length: int | None = None,
) -> TokenizedBatch:
    """Tokenize GSM8K prompts and answers with completion-only masking."""
    if len(prompts) != len(answers):
        raise ValueError("prompts and answers must have the same length")

    formatted = [format_gemma_chat(p, a) for p, a in zip(prompts, answers, strict=True)]
    enc = tokenizer(
        formatted,
        padding=True,
        truncation=max_length is not None,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = enc["input_ids"].clone()
    labels = apply_completion_only_mask(enc["input_ids"], labels, tokenizer)
    return TokenizedBatch(enc["input_ids"], enc["attention_mask"], labels)


def chunk_texts_to_blocks(
    tokenizer: PreTrainedTokenizer,
    texts: Iterable[str],
    block_size: int,
) -> List[torch.Tensor]:
    """Chunk texts into fixed-size token blocks for causal LM training."""
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    all_ids: List[int] = []
    for text in texts:
        all_ids.extend(tokenizer.encode(text, add_special_tokens=False))

    blocks: List[torch.Tensor] = []
    for i in range(0, len(all_ids) - block_size + 1, block_size):
        block = torch.tensor(all_ids[i : i + block_size], dtype=torch.long)
        blocks.append(block)
    return blocks
