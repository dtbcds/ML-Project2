#!/bin/bash
#SBATCH --job-name=DAH-math50-steps
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=math50-steps-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

tag=rl_math50_ast_functions_mixed40
for step in 200 400 600 800 1000; do
  checkpoint="$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag/model_$(printf '%06d' "$step").pt"
  [[ -f "$checkpoint" ]] || continue
  python -u -m scripts.evaluate --model "rl:$tag:$step" \
    --output "results/${tag}_step${step}.json"
done
