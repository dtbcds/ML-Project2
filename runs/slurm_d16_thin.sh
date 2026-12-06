#!/bin/bash
#SBATCH --job-name=DAH-d16-thin
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --output=d16-thin-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

python -m scripts.check_flops --depth=16 --aspect-ratio=48

base=d16_thin_c1
tag=${base}_hard_fine_tinygsm
python -u -m scripts.base_train \
  --depth=16 --aspect-ratio=48 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=16 --num-iterations=1960 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot:0.33" \
  --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=16 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "More depth at similar FLOPs improves math and code accuracy" \
  --evaluation "results/$tag.json"
