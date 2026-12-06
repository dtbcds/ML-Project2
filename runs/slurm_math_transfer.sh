#!/bin/bash
#SBATCH --job-name=DAH-transfer
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%2
#SBATCH --output=transfer-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

names=(nl python mixed)
mixtures=(
  "gsm8k:7,mbpp:8,tinygsm:1,smoltalk:1"
  "gsm8k:1,mbpp:8,tinygsm:3,smoltalk:1"
  "gsm8k:4,mbpp:8,tinygsm:2,smoltalk:1"
)
tag="d12_c1_transfer_${names[$SLURM_ARRAY_TASK_ID]}"

python -u -m scripts.chat_sft --model-tag=d12_c1 --output-tag="$tag" \
  --mixture="${mixtures[$SLURM_ARRAY_TASK_ID]}" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H4: Python mathematical solutions transfer to other tasks" \
  --evaluation "results/$tag.json"
