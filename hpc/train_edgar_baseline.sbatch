#!/bin/bash
#SBATCH --job-name=train_edgar_base
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j_edgar_base.out

# Load secrets
source ~/.env

export GLOBAL_CACHE=$PWD/.scratch_cache
mkdir -p $GLOBAL_CACHE

# Apptainer-specific variables that force the container to use scratch
export APPTAINERENV_HF_HOME=$GLOBAL_CACHE/huggingface
export APPTAINERENV_HF_DATASETS_CACHE=$GLOBAL_CACHE/huggingface/datasets
export APPTAINERENV_TRITON_CACHE_DIR=$GLOBAL_CACHE/triton
export APPTAINERENV_TORCH_HOME=$GLOBAL_CACHE/torch
export APPTAINERENV_XDG_CACHE_HOME=$GLOBAL_CACHE/xdg
export APPTAINERENV_PIP_CACHE_DIR=$GLOBAL_CACHE/pip

echo "🚀 Starting Standard LoRA Baseline on SEC-EDGAR..."

apptainer run --nv --env HF_TOKEN=$HF_TOKEN pytorch.sif .venv/bin/python scripts/train_adapter.py \
    --dataset edgar \
    --method lora \
    --prev_adapter checkpoints/lora_gsm8k \
    --output_dir checkpoints/lora_edgar_baseline \
    --max_steps 5000 \
    --batch_size 16 \
    --grad_accum 1

echo "✅ EDGAR Baseline Training Completed!"