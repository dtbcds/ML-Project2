#!/bin/bash
#SBATCH --job-name=DAH-final-sft
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-1%2
#SBATCH --output=final-sft-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

strategies=(random hard_fine_tinygsm)
strategy="${strategies[$SLURM_ARRAY_TASK_ID]}"
tag="d12_final_c1_${strategy}"

python -u -m scripts.chat_sft --model-tag=d12_final_c1 --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum="$strategy" --curriculum-seed=42 --scores-dir=results \
  --num-iterations=-1 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H3: hybrid hard-first curriculum improves full-budget d12 accuracy" \
  --evaluation "results/$tag.json"
