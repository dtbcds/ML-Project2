#!/bin/bash
#SBATCH --job-name=DAH-neuron-protect
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=neuron-protect-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

modes=(task10 task30 weighted30 random10)
mode="${modes[$SLURM_ARRAY_TASK_ID]}"
tag="rl_ast_functions_$mode"
python -u -m scripts.protect_neurons protect --mode="$mode"
python -u -m scripts.evaluate --model "rl:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
