from __future__ import annotations

import argparse
import concurrent.futures
import sys
import os
import json
from pathlib import Path

# --- ABSOLUTE PATH FIX ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from datasets import load_dataset, Value
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments
from trl import SFTConfig, SFTTrainer
from huggingface_hub import list_repo_files, hf_hub_download
import pyarrow.parquet as pq


from src.model_utils import load_gemma_model, load_gemma_tokenizer
from src.olorasfttrainer import OLoraSFTTrainer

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
    prompt_messages = [
        {"role": "user", "content": f"Solve this math problem. Reason step-by-step. End your final response exactly with: 'The final answer is [number]'.\n\nProblem: {example['question']}"}
    ]
    prompt_str = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    completion_str = example['answer'] + tokenizer.eos_token
    return {"prompt": prompt_str, "completion": completion_str}

def train_gsm8k_lora(args: argparse.Namespace):
    model = load_gemma_model(args.model_id)
    tokenizer = load_gemma_tokenizer(args.model_id)
    tokenizer.padding_side = "right" 

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    dataset = dataset.map(lambda x: format_gsm8k_row(x, tokenizer), remove_columns=dataset.column_names)

    lora_config = LoraConfig(
        r=128,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        bf16=True, 
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_torch_fused",
        report_to="none", 
        max_length=1024,
        completion_only_loss=True, 
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        args=training_args,
    )

    print(f"\n[+] Starting {args.method.upper()} training on {args.dataset.upper()}...")
    trainer.train()
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[+] Adapter saved to {args.output_dir}")

def materialize_edgar_to_disk(files, num_required, output_filepath):
    """
    Downloads shards and writes valid rows directly to a JSONL file on the scratch drive.
    Completely bypasses Hugging Face's recursive pickling bugs.
    """
    yielded_records = 0
    with open(output_filepath, 'w', encoding='utf-8') as f:
        for shard_path in files:
            try:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = executor.submit(
                    hf_hub_download,
                    repo_id="TeraflopAI/SEC-EDGAR",
                    filename=shard_path,
                    repo_type="dataset"
                )
                local_path = future.result(timeout=180)
                executor.shutdown(wait=False)

                parquet_file = pq.ParquetFile(local_path)
                for batch in parquet_file.iter_batches(batch_size=50):
                    records = batch.to_pylist()
                    for row in records:
                        f.write(json.dumps(row) + "\n")
                        yielded_records += 1
                        if yielded_records >= num_required:
                            return
            except Exception as e:
                print(f"\n[!] Skipping corrupted shard {shard_path}: {e}")
                continue

def train_edgar_lora(args: argparse.Namespace):
    model = load_gemma_model(args.model_id)
    tokenizer = load_gemma_tokenizer(args.model_id)
    tokenizer.padding_side = "right" 

    num_required_samples = args.batch_size * args.grad_accum * args.max_steps

    print(f"\n[-] Querying Hugging Face API to locate SEC-EDGAR shards...")
    repo_files = list_repo_files("TeraflopAI/SEC-EDGAR", repo_type="dataset")
    parquet_files = [f for f in repo_files if f.endswith(".parquet") and "train" in f.lower()]
    
    if not parquet_files:
        parquet_files = [f for f in repo_files if f.endswith(".parquet")]

    if not parquet_files:
        raise FileNotFoundError("Could not locate any Parquet files in the repository.")

    # ---------------------------------------------------------
    # WRITE-AHEAD LOGGING TO JSONL (BYPASSING DILL/PICKLE)
    # ---------------------------------------------------------
    # We write the pure dataset to a local file in the project directory first.
    # Apptainer implicitly grants write access here.
    os.makedirs("data", exist_ok=True)
    local_jsonl_path = f"data/edgar_subset_{num_required_samples}.jsonl"
    
    if not os.path.exists(local_jsonl_path):
        print(f"[-] Compiling fault-tolerant dataset to local file: {local_jsonl_path}...")
        materialize_edgar_to_disk(parquet_files, num_required_samples, local_jsonl_path)
        print(f"[+] Successfully materialized records to disk.")
    else:
        print(f"[+] Found existing compiled dataset at {local_jsonl_path}. Skipping download.")

    # Load natively. Hugging Face converts the JSONL into a memory-mapped Arrow file automatically.
    dataset = load_dataset("json", data_files=local_jsonl_path, split="train")
    # ---------------------------------------------------------

    text_field = next((f for f in ["text", "content", "document", "body"] if f in dataset.column_names), None)
    
    if not text_field:
        text_field = next((f for f in dataset.column_names if dataset.features[f].dtype == "string"), "text")

    print(f"[-] Casting '{text_field}' to 64-bit large_string to prevent PyArrow overflow...")
    dataset = dataset.cast_column(text_field, Value("large_string"))

    print(f"[-] Pre-truncating documents and dropping unused columns to speed up tokenization...")
    
    columns_to_remove = [col for col in dataset.column_names if col != text_field]

    dataset = dataset.map(
        lambda x: {text_field: [t[:10000] if t else "" for t in x[text_field]]}, 
        batched=True,
        num_proc=4,
        remove_columns=columns_to_remove,
        desc="Truncating text"
    )
    
    if args.prev_adapter:
        print(f"[-] Loading previous adapter weights from {args.prev_adapter} for continual learning...")
        from peft import PeftModel, LoraConfig

        # 1. Load base model + frozen Task 1 adapter
        model = PeftModel.from_pretrained(model, "checkpoints/lora_gsm8k", adapter_name="gsm8k")
        model.eval() # Freeze gsm8k adapter

        # 2. Add new trainable adapter for Task 2
        edgar_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model.add_adapter("edgar", edgar_config)
        model.set_adapter("edgar") # Only EDGAR receives gradients
    else:
        print("[-] No previous adapter provided. Initializing a fresh LoRA adapter...")
        lora_config = LoraConfig(
            r=128,
            lora_alpha=128,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    # 3. Inject O-LoRA Projections if requested
    if args.method == "o-lora":
        if not args.prev_adapter:
            raise ValueError("O-LoRA requires a --prev_adapter to calculate orthogonal projections.")
        from src.o_lora_wrapper import apply_olora_gradient_projections
        print(f"\n[-] Injecting O-LoRA gradient projection hooks...")
        hooks_applied = apply_olora_gradient_projections(model, args.prev_adapter)
        print(f"[+] Successfully bound {hooks_applied} orthogonal hooks to the backward pass.")

    training_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps, 
        learning_rate=5e-4,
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

    if args.method == "o-lora":
        trainer = OLoraSFTTrainer(
            model=model,
            train_dataset=dataset,
            processing_class=tokenizer,
            args=training_args,
            lambda_ortho=0.5,  # Matches the lambda_1 setting from the O-LoRA paper
        )
    else:
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            processing_class=tokenizer,
            args=training_args,
        )

    print(f"\n[+] Starting {args.method.upper()} training on {args.dataset.upper()}...")
    trainer.train()
    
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