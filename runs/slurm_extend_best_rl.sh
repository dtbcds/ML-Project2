#!/bin/bash
#SBATCH --job-name=DAH-extend-rl
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=extend-rl-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

case "$SLURM_ARRAY_TASK_ID" in
  0) label=100m; tokens=5e7 ;;
  1) label=200m; tokens=1e8 ;;
esac
tag="rl_ast_functions_extend_$label"

python -u -m scripts.chat_rl --source=rl \
  --model-tag=rl_ast_functions_mixed40 --output-tag="$tag" \
  --math-tokens="$tokens" --code-tokens="$tokens" --save-every=250
python -u -m scripts.evaluate --model "rl:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
