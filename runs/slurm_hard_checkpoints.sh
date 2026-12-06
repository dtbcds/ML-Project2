#!/bin/bash
#SBATCH --job-name=DAH-hard-ckpt
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --array=0-2%2
#SBATCH --output=hard-checkpoint-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

steps=(25 50 75)
step="${steps[$SLURM_ARRAY_TASK_ID]}"
python -u -m scripts.evaluate --model "sft:curriculum_hard:$step" \
  --output "results/curriculum_hard_step${step}.json" \
  --save-outputs "results/curriculum_hard_step${step}_outputs.jsonl"
