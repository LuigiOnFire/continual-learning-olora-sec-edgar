#!/bin/bash
#SBATCH --job-name=eval_olora
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j_eval.out

# Exit immediately if any command fails
set -e

# Load secrets
source ~/.env

# ==========================================
# PROTECT HOME DIRECTORY QUOTA
# ==========================================
export GLOBAL_CACHE=$PWD/.scratch_cache
mkdir -p $GLOBAL_CACHE

export APPTAINERENV_HF_HOME=$GLOBAL_CACHE/huggingface
export APPTAINERENV_HF_DATASETS_CACHE=$GLOBAL_CACHE/huggingface/datasets
export APPTAINERENV_TRITON_CACHE_DIR=$GLOBAL_CACHE/triton
export APPTAINERENV_TORCH_HOME=$GLOBAL_CACHE/torch
export APPTAINERENV_XDG_CACHE_HOME=$GLOBAL_CACHE/xdg
export APPTAINERENV_PIP_CACHE_DIR=$GLOBAL_CACHE/pip
# ==========================================

# Set evaluation sample size (200 is statistically solid without taking hours)
SAMPLES=200
BATCH_SIZE=8

echo "🚀 Starting Full Pipeline Evaluation on $HOSTNAME..."

echo "--------------------------------------------------"
echo "1/4: Evaluating Base Gemma Model (Zero-Shot Baseline)"
apptainer run --nv --env HF_TOKEN=$HF_TOKEN pytorch.sif .venv/bin/python scripts/eval_model.py \
    --dataset both \
    --max_samples $SAMPLES \
    --batch_size $BATCH_SIZE \
    --output_dir data/eval_logs/1_base_model

echo "--------------------------------------------------"
echo "2/4: Evaluating GSM8K Adapter (Pre-Continual Learning)"
apptainer run --nv --env HF_TOKEN=$HF_TOKEN pytorch.sif .venv/bin/python scripts/eval_model.py \
    --adapter checkpoints/lora_gsm8k \
    --dataset both \
    --max_samples $SAMPLES \
    --batch_size $BATCH_SIZE \
    --output_dir data/eval_logs/2_gsm8k_only

echo "--------------------------------------------------"
echo "3/4: Evaluating Condition A (Standard Continual LoRA)"
# We expect this to have good EDGAR perplexity but terrible GSM8K accuracy (Catastrophic Forgetting)
apptainer run --nv --env HF_TOKEN=$HF_TOKEN pytorch.sif .venv/bin/python scripts/eval_model.py \
    --adapter checkpoints/lora_edgar_baseline \
    --dataset both \
    --max_samples $SAMPLES \
    --batch_size $BATCH_SIZE \
    --output_dir data/eval_logs/3_condition_a_standard

echo "--------------------------------------------------"
echo "4/4: Evaluating Condition B (O-LoRA)"
# We expect this to have good EDGAR perplexity AND retain the high GSM8K accuracy
apptainer run --nv --env HF_TOKEN=$HF_TOKEN pytorch.sif .venv/bin/python scripts/eval_model.py \
    --adapter checkpoints/olora_edgar \
    --dataset both \
    --max_samples $SAMPLES \
    --batch_size $BATCH_SIZE \
    --output_dir data/eval_logs/4_condition_b_olora

echo "✅ All Evaluations Completed Successfully!"