#!/bin/bash
echo "🚀 Initializing Continual Learning Workspace..."

# 1. Create necessary directories on scratch
echo "📁 Setting up directories..."
export SCRATCH_DIR=/scratch.hpc/$USER
mkdir -p $SCRATCH_DIR/.cache/huggingface
mkdir -p logs checkpoints data

# 2. Scaffold the secure .env vault in the user's home directory
if [ ! -f ~/.env ]; then
    echo "🔐 Creating secure ~/.env template..."
    echo "# Hugging Face Token" > ~/.env
    echo "HF_TOKEN=your_hf_token_here" >> ~/.env
    chmod 600 ~/.env
    echo "⚠️  ACTION REQUIRED: Please run 'nano ~/.env' to add your HF_TOKEN!"
else
    echo "✅ Secure ~/.env file already exists."
fi

# 3. Submit the heavy lifting to Slurm!
echo "🐳 Submitting Apptainer and Python setup job to Slurm..."
sbatch hpc/setup_env.sbatch

echo "🎉 Workspace initialization triggered! Use 'squeue -u $USER' to monitor the setup."