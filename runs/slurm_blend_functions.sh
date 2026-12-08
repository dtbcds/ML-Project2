#!/bin/bash
#SBATCH --job-name=DAH-blend-func
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=blend-func-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

for step in 800 900 1000; do
  python -u -m scripts.evaluate --model "rl:rl_ast_functions_mixed40:$step" \
    --output "results/rl_ast_functions_mixed40_step${step}.json"
done

for weight in 0.50 0.75 0.90 0.95; do
  pct=${weight#0.}
  tag="rl_ast_functions_blend${pct}"
  python -u -m scripts.blend_checkpoints \
    --sft-tag=sft_ast_functions --rl-tag=rl_ast_functions_mixed40 \
    --rl-weight="$weight" --output-tag="$tag"
  python -u -m scripts.evaluate --model "rl:$tag" \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
done
