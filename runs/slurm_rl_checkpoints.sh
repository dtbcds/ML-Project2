#!/bin/bash
#SBATCH --job-name=DAH-rl-ckpt
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=rl-checkpoints-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

tag="${RL_TAG:-rl_codeparrot_ast_mixed40}"
shopt -s nullglob
checkpoints=("$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag"/model_*.pt)
if ((${#checkpoints[@]} == 0)); then
  echo "No checkpoints found for $tag" >&2
  exit 1
fi

for path in "${checkpoints[@]}"; do
  file=${path##*/}
  step=${file#model_}
  step=$((10#${step%.pt}))
  python -u -m scripts.evaluate --model "rl:$tag:$step" \
    --output "results/${tag}_step${step}.json"
done
