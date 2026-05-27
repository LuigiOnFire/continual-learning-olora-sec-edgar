from __future__ import annotations

import argparse
from typing import Iterable, List, Optional

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizer

from src.data_utils import format_gemma_chat, chunk_texts_to_blocks
from src.metrics import extract_gsm8k_answer, perplexity_from_loss
from src.model_utils import load_gemma_model, load_gemma_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate adapters on GSM8K and SEC-EDGAR.")
    parser.add_argument("--model_id", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="both", choices=["gsm8k", "edgar", "both"])
    parser.add_argument("--edgar_dataset", type=str, default="TeraflopAI/SEC-EDGAR")
    parser.add_argument("--edgar_split", type=str, default="train")
    parser.add_argument("--edgar_text_field", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    return parser.parse_args()


def load_model_and_tokenizer(model_id: str, adapter: Optional[str]) -> tuple[torch.nn.Module, PreTrainedTokenizer]:
    model = load_gemma_model(model_id=model_id)
    tokenizer = load_gemma_tokenizer(model_id=model_id)

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()

    return model, tokenizer


def get_model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def iter_edgar_texts_from_hf(
    dataset_name: str,
    split: str,
    max_samples: int,
    text_field: str | None,
) -> Iterable[str]:
    dataset = load_dataset(dataset_name, split=split)
    dataset = dataset.select(range(min(max_samples, len(dataset))))

    if text_field is None:
        candidate_fields = ["text", "content", "document", "body"]
        for field in candidate_fields:
            if field in dataset.column_names:
                text_field = field
                break
        if text_field is None:
            for field in dataset.column_names:
                if dataset.features[field].dtype == "string":
                    text_field = field
                    break
    if text_field is None:
        raise ValueError("No suitable text field found in SEC-EDGAR dataset")

    for item in dataset:
        value = item.get(text_field)
        if value:
            yield str(value)


def evaluate_gsm8k(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    max_samples: int,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
) -> float:
    dataset = load_dataset("gsm8k", "main", split="test")
    dataset = dataset.select(range(min(max_samples, len(dataset))))

    tokenizer.padding_side = "left"
    device = get_model_device(model)

    correct = 0
    total = 0

    for start in range(0, len(dataset), batch_size):
        batch = dataset[start : start + batch_size]
        prompts = [format_gemma_chat(q) for q in batch["question"]]
        targets = [extract_gsm8k_answer(a) for a in batch["answer"]]

        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for pred_text, target in zip(decoded, targets, strict=True):
            pred = extract_gsm8k_answer(pred_text)
            if pred is not None and target is not None and pred == target:
                correct += 1
            total += 1

    return 100.0 * correct / max(total, 1)


def evaluate_edgar_perplexity(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    edgar_dataset: str,
    edgar_split: str,
    edgar_text_field: str | None,
    max_samples: int,
    batch_size: int,
    max_length: int,
) -> float:
    texts = list(iter_edgar_texts_from_hf(edgar_dataset, edgar_split, max_samples, edgar_text_field))
    blocks = chunk_texts_to_blocks(tokenizer, texts, block_size=max_length)

    if not blocks:
        raise ValueError("No EDGAR blocks available for evaluation")

    device = get_model_device(model)
    total_loss = 0.0
    total_tokens = 0

    for start in range(0, len(blocks), batch_size):
        batch = blocks[start : start + batch_size]
        input_ids = torch.stack(batch, dim=0).to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)

        loss = float(outputs.loss)
        tokens = input_ids.numel()
        total_loss += loss * tokens
        total_tokens += tokens

    mean_loss = total_loss / max(total_tokens, 1)
    return perplexity_from_loss(mean_loss)


def main() -> None:
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter)

    if args.dataset in {"gsm8k", "both"}:
        acc = evaluate_gsm8k(
            model,
            tokenizer,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"GSM8K exact match: {acc:.2f}%")

    if args.dataset in {"edgar", "both"}:
        ppl = evaluate_edgar_perplexity(
            model,
            tokenizer,
            edgar_dataset=args.edgar_dataset,
            edgar_split=args.edgar_split,
            edgar_text_field=args.edgar_text_field,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        print(f"EDGAR perplexity: {ppl:.4f}")


if __name__ == "__main__":
    main()
