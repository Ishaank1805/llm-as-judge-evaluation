#!/bin/bash
#SBATCH --job-name=mt_llm_judge_build
#SBATCH --output=logs/build_%j.out
#SBATCH --error=logs/build_%j.err
#SBATCH --time=2:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#
# Run with:  sbatch scripts/build_dataset.sbatch
#
# Use this if running data/build_dataset.py directly on a login node
# gets killed by the cluster's per-process memory cap. Compute nodes
# normally have no such cap.

set -euo pipefail
mkdir -p logs

cd "$SLURM_SUBMIT_DIR"

# Conda env (edit if your env is named differently)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pyg

# HF auth + cache config
export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN before sbatch (or write to ~/.hf_token)}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export SCRATCH_DIR=/scratch/ishaan.karan/mt_llm_judge

# Visible GPU (SLURM should hand us one)
nvidia-smi || true
echo "Free RAM:"; free -h
echo "Free disk on scratch:"; df -h /scratch/ishaan.karan

python data/build_dataset.py
