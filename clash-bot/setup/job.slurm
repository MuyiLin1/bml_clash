#!/usr/bin/env bash
# Template for clusters with SLURM. Usage (from the repo root):
#   sbatch setup/job.slurm python -m pipeline.verify --root $DATA_ROOT \
#          --replays runs/coverage/supported_replays.parquet --out runs/verify_001 --workers 32
# The simulator check needs CPUs, not a GPU; ask for a GPU only for training jobs.
#SBATCH --job-name=clash
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm-%j.out
##SBATCH --gres=gpu:1          # uncomment for training jobs
##SBATCH --partition=...       # fill in your cluster's partition
set -euo pipefail
source .venv/bin/activate
echo "host $(hostname)  job $SLURM_JOB_ID  cpus $SLURM_CPUS_PER_TASK"
"$@"
