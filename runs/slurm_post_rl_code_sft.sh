#!/bin/bash
#SBATCH --job-name=DAH-postrl-code
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=postrl-code-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

case "$SLURM_ARRAY_TASK_ID" in
  0) label=mbpp; mixture="mbpp:8" ;;
  1) label=functions; mixture="mbpp:8,magicoder_functions:0.1" ;;
esac
tag="postrl_code_$label"

python -u -m scripts.chat_sft --source=rl \
  --model-tag=rl_ast_functions_mixed40 --output-tag="$tag" \
  --mixture="$mixture" --load-optimizer=0 \
  --num-iterations=8 --batch-size=32 --device-batch-size=32 \
  --init-lr-frac=0.01 --warmdown-ratio=1 \
  --eval-every=-1 --eval-tokens=65536 --val-every=-1 --save-every=4

for step in 4 8; do
  python -u -m scripts.evaluate --model "sft:$tag:$step" \
    --output "results/${tag}_step${step}.json" \
    --save-outputs "results/${tag}_step${step}_outputs.jsonl"
done
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Short post-RL code SFT restores MBPP without erasing RL math gains" \
  --evaluation "results/${tag}_step8.json"
