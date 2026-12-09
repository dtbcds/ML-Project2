#!/bin/bash
#SBATCH --job-name=DAH-rl-sftsteps
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=rl-sftsteps-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

steps=(20 40 60 80)
step="${steps[$SLURM_ARRAY_TASK_ID]}"
tag="rl_ast_functions_sft${step}"
python -u -m scripts.chat_rl \
  --model-tag=sft_ast_functions_steps --model-step="$step" \
  --output-tag="$tag" --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Earlier function SFT checkpoint improves fixed RL outcome" \
  --evaluation "results/$tag.json"
