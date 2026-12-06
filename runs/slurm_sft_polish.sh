#!/bin/bash
#SBATCH --job-name=DAH-sft-polish
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=sft-polish-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

tag=d12_c1_hard_fine_tinygsm_polish10
python -u -m scripts.chat_sft --source=sft \
  --model-tag=d12_c1_hard_fine_tinygsm --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8" --curriculum=random \
  --curriculum-seed=42 --scores-dir=results \
  --num-iterations=10 --batch-size=512 --device-batch-size=32 \
  --init-lr-frac=0.25 --warmdown-ratio=1 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Short GSM8K and MBPP format polish improves greedy accuracy" \
  --evaluation "results/$tag.json"
