#!/bin/bash
#SBATCH --job-name=DAH-loss
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%2
#SBATCH --output=loss-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

seed=$((42 + SLURM_ARRAY_TASK_ID))
tag="curriculum_loss_seed${seed}"

python -u -m scripts.chat_sft --model-tag=proxy_c1 --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum=adaptive --adaptive-signal=loss --curriculum-seed="$seed" \
  --scores-dir=results --num-iterations=-1 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --data-flops "$(cat "results/${tag}_probe_flops.txt")" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H3: loss-based bucket sampling versus learning progress" \
  --evaluation "results/$tag.json"
