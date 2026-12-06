#!/bin/bash
#SBATCH --job-name=DAH-decay20
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=16:00:00
#SBATCH --output=decay20-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

base=d12_c1_decay20
tag=${base}_hard_fine_tinygsm
python -u -m scripts.base_train \
  --depth=12 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=2520 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot:0.33" \
  --warmdown-ratio=0.20 --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Shorter pretraining LR decay improves accuracy at matched FLOPs" \
  --evaluation "results/$tag.json"
