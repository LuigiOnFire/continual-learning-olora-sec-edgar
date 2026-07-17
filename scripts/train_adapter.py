from __future__ import annotations

import argparse
import concurrent.futures
from email.policy import default
import sys
from pathlib import Path

# --- ABSOLUTE PATH FIX ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments
from trl import SFTConfig, SFTTrainer
from huggingface_hub import list_repo_files, hf_hub_download
import pyarrow as pa
import pyarrow.parquet as pq

from src.model_utils import load_gemma_model, load_gemma_tokenizer
# Example usage:  python3 scripts/train_adapter.py --dataset edgar --method o-lora --prev_adapter checkpoints/gsm8k_adapter --output_dir checkpoints/lora_edgar_adapter
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LoRA adapters for Continual Learning.")
    parser.add_argument("--model_id", type=str, default="google/gemma-2-2b-it")
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "edgar"])
    parser.add_argument("--method", type=str, default="lora", choices=["lora", "o-lora"])
    parser.add_argument("--prev_adapter", type=str, default=None, help="Path to previous adapter (Required for O-LoRA)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/adapter")
    parser.add_argument("--epochs", type=int, default=1, help="Used for static datasets like GSM8K")
    parser.add_argument("--max_steps", type=int, default=1000, help="Hard ceiling for training steps")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    return parser.parse_args()

def format_gsm8k_row(example, tokenizer):
    """Maps the raw dataset rows into TRL's prompt-completion string format."""
    prompt_messages = [
        {"role": "user", "content": f"Solve this math problem. Reason step-by-step. End your final response exactly with: 'The final answer is [number]'.\n\nProblem: {example['question']}"}
    ]
    
    # 1. Generate the string up to the start of the model's turn
    # This automatically adds the <start_of_turn>user...<end_of_turn>\n<start_of_turn>model\n formatting
    prompt_str = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    
    # 2. The completion is just the raw answer plus the EOS token so the model learns to stop
    completion_str = example['answer'] + tokenizer.eos_token
    
    return {
        "prompt": prompt_str,
        "completion": completion_str
    }

def train_gsm8k_lora(args: argparse.Namespace):
    model = load_gemma_model(args.model_id)
    tokenizer = load_gemma_tokenizer(args.model_id)
    tokenizer.padding_side = "right" # SFTTrainer requires right padding

    # Re-import load_dataset just for GSM8K since it's small and safe
    from datasets import load_dataset 
    dataset = load_dataset("gsm8k", "main", split="train")

    dataset = dataset.map(lambda x: format_gsm8k_row(x, tokenizer), remove_columns=dataset.column_names)

    # 1. Define the LoRA Configuration
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    # 2. Training Arguments
    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        bf16=True, # Gemma 2 natively supports and prefers bfloat16
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_torch_fused",
        report_to="none", 
        max_length=1024,
        completion_only_loss=True, 
    )

    # 3. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        args=training_args,
    )

    print(f"\n[+] Starting {args.method.upper()} training on {args.dataset.upper()}...")
    trainer.train()
    
    # Save the final adapter weights
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[+] Adapter saved to {args.output_dir}")

def train_edgar_lora(args: argparse.Namespace):
    model = load_gemma_model(args.model_id)
    tokenizer = load_gemma_tokenizer(args.model_id)
    tokenizer.padding_side = "right" 

    num_required_samples = args.batch_size * args.grad_accum * args.max_steps

    print(f"\n[-] Querying Hugging Face API to locate a valid SEC-EDGAR shard...")
    repo_files = list_repo_files("TeraflopAI/SEC-EDGAR", repo_type="dataset")
    parquet_files = [f for f in repo_files if f.endswith(".parquet") and "train" in f.lower()]
    
    if not parquet_files:
        parquet_files = [f for f in repo_files if f.endswith(".parquet")]

    if not parquet_files:
        raise FileNotFoundError("Could not locate any Parquet files in the TeraflopAI/SEC-EDGAR repository.")

    # FIXED: Use memory-efficient batch streaming instead of loading whole tables.
    accumulated_rows = []
    accumulated_records = 0

    for shard_path in parquet_files:
        try:
            print(f"\n[-] Attempting to download and parse shard: {shard_path}")
            
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(
                hf_hub_download,
                repo_id="TeraflopAI/SEC-EDGAR",
                filename=shard_path,
                repo_type="dataset",
                force_download=True  # Overwrite corrupted local cache
            )
            
            try:
                local_path = future.result(timeout=180)
            except concurrent.futures.TimeoutError:
                executor.shutdown(wait=False, cancel_futures=True)
                raise TimeoutError("Download hung indefinitely. TCP connection likely dropped.")
                
            executor.shutdown(wait=False)

            # Read the local file in small batches to prevent RAM OOM kills
            parquet_file = pq.ParquetFile(local_path)
            for batch in parquet_file.iter_batches(batch_size=200):
                records = batch.to_pylist()
                for row in records:
                    if accumulated_records < num_required_samples:
                        accumulated_rows.append(row)
                        accumulated_records += 1
                
                if accumulated_records >= num_required_samples:
                    break
            
            print(f"[+] Processed shard. Total accumulated records: {accumulated_records}/{num_required_samples}")

            if accumulated_records >= num_required_samples:
                break
                
        except Exception as e:
            print(f"[!] Corruption, parse error, or timeout on {shard_path}: {e}")
            print("[-] Falling back to the next available shard to guarantee stability...")
            continue

    if accumulated_records < num_required_samples:
        raise RuntimeError("Exhausted available Parquet shards without finding enough valid records.")

    # Create dataset directly from Python list, avoiding massive Arrow table concatenation
    dataset = Dataset.from_list(accumulated_rows)
    print(f"\n[+] Successfully materialized {len(dataset)} records directly into memory.")

    text_field = next((f for f in ["text", "content", "document", "body"] if f in dataset.column_names), None)
    if not text_field:
        text_field = next((f for f in dataset.column_names if dataset.features[f].dtype == "string"), "text")

    # 1. Define the LoRA Configuration
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 2. Manually apply PEFT so we can inject hooks before the trainer takes over
    model = get_peft_model(model, lora_config)

    # 3. Inject O-LoRA Projections if requested
    if args.method == "o-lora":
        from src.o_lora_wrapper import apply_olora_gradient_projections
        print(f"\n[-] Injecting O-LoRA gradient projection hooks from {args.prev_adapter}...")
        hooks_applied = apply_olora_gradient_projections(model, args.prev_adapter)
        print(f"[+] Successfully bound {hooks_applied} orthogonal hooks to the backward pass.")

    # 4. Training Arguments
    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps, 
        learning_rate=2e-4,
        bf16=True, 
        logging_steps=10,
        save_strategy="steps", 
        save_steps=500,
        optim="adamw_torch_fused",
        report_to="none", 
        max_length=1024,
        packing=False, 
        dataset_text_field=text_field,
    )

    # 5. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=training_args,
    )

    print(f"\n[+] Starting {args.method.upper()} training on {args.dataset.upper()}...")
    trainer.train()
    
    # Save the final adapter weights
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[+] Adapter saved to {args.output_dir}")


def main():
    args = parse_args()
    
    if args.method == "o-lora" and not args.prev_adapter:
        raise ValueError("O-LoRA requires a --prev_adapter path to calculate orthogonal projections.")
        
    if args.dataset == "gsm8k":
        train_gsm8k_lora(args)  
    elif args.dataset == "edgar":
        train_edgar_lora(args)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

if __name__ == "__main__":
    main()