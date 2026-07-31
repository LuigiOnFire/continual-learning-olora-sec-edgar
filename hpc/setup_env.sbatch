#!/bin/bash
#SBATCH --job-name=setup_env
#SBATCH --nodes=1
#SBATCH --partition=l40s 
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j_setup.out

echo "Starting environment setup on $HOSTNAME"

export SCRATCH_DIR=/scratch.hpc/$USER
export APPTAINER_CACHEDIR=$SCRATCH_DIR/.apptainer_cache
export APPTAINER_TMPDIR=$SCRATCH_DIR/.apptainer_tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR

echo "Pulling NVIDIA PyTorch Apptainer image..."
apptainer pull --force pytorch.sif docker://pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

echo "Creating .venv inside the container..."
apptainer run --nv pytorch.sif python -m venv .venv

echo "Installing dependencies..."
apptainer run --nv pytorch.sif .venv/bin/pip install --upgrade pip
apptainer run --nv pytorch.sif .venv/bin/pip install torch transformers peft trl datasets accelerate huggingface_hub pyarrow

echo "Cleaning up Apptainer caches..."
rm -rf $APPTAINER_CACHEDIR $APPTAINER_TMPDIR

echo "✅ Setup complete! You are ready to run the pipeline."