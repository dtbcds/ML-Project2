#!/bin/bash
#SBATCH --job-name=DAH-hard-mix
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-1%2
#SBATCH --output=hard-mixture-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

names=(mbpp16 gsm8k8)
mixtures=(
  "gsm8k:4,mbpp:16,tinygsm:1,smoltalk:1"
  "gsm8k:8,mbpp:8,tinygsm:1,smoltalk:1"
)
name="${names[$SLURM_ARRAY_TASK_ID]}"
tag="d12_c1_hard_${name}"

python -u -m scripts.chat_sft --model-tag=d12_c1 --output-tag="$tag" \
  --mixture="${mixtures[$SLURM_ARRAY_TASK_ID]}" \
  --curriculum=hard --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H3: source exposure improves hard-first d12 accuracy" \
  --evaluation "results/$tag.json"
