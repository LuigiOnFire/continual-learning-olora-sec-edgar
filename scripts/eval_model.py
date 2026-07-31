from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

# --- PATH FIX ---
# Dynamically add the script's parent directory to sys.path.
# This allows 'python3 eval_model.py' to resolve 'src' modules without 'python3 -m'.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizer

from src.data_utils import format_gemma_chat, chunk_texts_to_blocks
from src.metrics import extract_gsm8k_answer, perplexity_from_loss
from src.model_utils import load_gemma_model, load_gemma_tokenizer

GSM8K_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass(frozen=True)
class EvalExample:
    question: str
    gold_text: str
    prediction_text: str
    extracted_gold_number: float | None
    extracted_pred_number: float | None
    correct: bool


def _extract_number(text: str) -> float | None:
    match = GSM8K_NUMBER_RE.findall(text)
    if not match:
        return None
    value = match[-1].replace(",", "")
    try:
        return float(value)
    except ValueError:
        return None


def _build_gsm8k_prompt(tokenizer: PreTrainedTokenizer, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": f"Solve this math problem. Reason step-by-step. End your final response exactly with: 'The final answer is [number]'.\n\nProblem: {question}",
        }
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return format_gemma_chat(messages[0]["content"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate adapters on GSM8K and SEC-EDGAR.")
    parser.add_argument("--model_id", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="both", choices=["gsm8k", "edgar", "both"])
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="data/eval_logs")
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
    dataset = load_dataset(dataset_name, split=split, streaming=True)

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

    for item in itertools.islice(dataset, max_samples):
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
) -> tuple[float, list[EvalExample]]:
    if max_new_tokens <= 128:
        max_new_tokens = 512

    dataset = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
    tokenizer.padding_side = "left"
    device = get_model_device(model)

    correct = 0
    total = 0
    details: list[EvalExample] = []

    batch_questions: list[str] = []
    batch_answers: list[str] = []

    for item in itertools.islice(dataset, max_samples):
        batch_questions.append(item["question"])
        batch_answers.append(item["answer"])

        if len(batch_questions) < batch_size:
            continue

        prompts = [_build_gsm8k_prompt(tokenizer, q) for q in batch_questions]
        targets = [extract_gsm8k_answer(a) for a in batch_answers]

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
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_start_idx = input_ids.shape[1]
        
        for row_idx, (target, question, gold_text) in enumerate(
            zip(targets, batch_questions, batch_answers, strict=True)
        ):
            pred_tokens = outputs[row_idx][gen_start_idx:]
            pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True)

            pred_num = _extract_number(pred_text)
            gold_num = _extract_number(target) if target else _extract_number(gold_text)
            
            is_correct = pred_num is not None and gold_num is not None and abs(pred_num - gold_num) < 1e-6
            if is_correct:
                correct += 1
            total += 1

            details.append(
                EvalExample(
                    question=question,
                    gold_text=gold_text,
                    prediction_text=pred_text.strip(),
                    extracted_gold_number=gold_num,
                    extracted_pred_number=pred_num,
                    correct=is_correct,
                )
            )

        batch_questions.clear()
        batch_answers.clear()

    # Process remainder batch
    if batch_questions:
        prompts = [_build_gsm8k_prompt(tokenizer, q) for q in batch_questions]
        targets = [extract_gsm8k_answer(a) for a in batch_answers]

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
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_start_idx = input_ids.shape[1]
        
        for row_idx, (target, question, gold_text) in enumerate(
            zip(targets, batch_questions, batch_answers, strict=True)
        ):
            pred_tokens = outputs[row_idx][gen_start_idx:]
            pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True)

            pred_num = _extract_number(pred_text)
            gold_num = _extract_number(target) if target else _extract_number(gold_text)
            
            is_correct = pred_num is not None and gold_num is not None and abs(pred_num - gold_num) < 1e-6
            if is_correct:
                correct += 1
            total += 1
            details.append(
                EvalExample(
                    question=question,
                    gold_text=gold_text,
                    prediction_text=pred_text.strip(),
                    extracted_gold_number=gold_num,
                    extracted_pred_number=pred_num,
                    correct=is_correct,
                )
            )

    return 100.0 * correct / max(total, 1), details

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

def save_eval_logs(output_dir: str, metrics: dict, details: list[EvalExample] | None = None) -> None:
    """Saves a JSON payload containing the evaluation metrics and granular GSM8K details."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = out_path / f"eval_results_{timestamp}.json"
    
    payload = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
        "gsm8k_details": [asdict(d) for d in details] if details else []
    }
    
    with log_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
        
    print(f"\n[+] Results logged to: {log_file}")

def main() -> None:
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter)

    results = {
        "model_id": args.model_id,
        "adapter": args.adapter,
        "dataset": args.dataset,
        "max_samples": args.max_samples
    }
    details = None

    if args.dataset in {"gsm8k", "both"}:
        acc, details = evaluate_gsm8k(
            model,
            tokenizer,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
        )
        results["gsm8k_exact_match"] = acc
        print(f"GSM8K exact match: {acc:.2f}%")

    if args.dataset in {"edgar", "both"}:
        ppl = evaluate_edgar_perplexity(
            model,
            tokenizer,
            edgar_dataset="TeraflopAI/SEC-EDGAR",
            edgar_split="train",
            edgar_text_field=None,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        results["edgar_perplexity"] = ppl
        print(f"EDGAR perplexity: {ppl:.4f}")

    # Log metrics to file
    save_eval_logs(args.output_dir, metrics=results, details=details)


if __name__ == "__main__":
    main()