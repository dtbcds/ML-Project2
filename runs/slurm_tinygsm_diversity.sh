#!/bin/bash
#SBATCH --job-name=DAH-tinygsm-data
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=tinygsm-diversity-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

python -u -m scripts.prepare_data --config configs/data/tinygsm_unique.json
python -u -m scripts.score_sft --source=tinygsm_unique --domain=code

for kind in repeated unique; do
  if [ "$kind" = repeated ]; then
    mixture="gsm8k:4,mbpp:8,tinygsm:3,smoltalk:1"
  else
    mixture="gsm8k:4,mbpp:8,tinygsm_unique:1,smoltalk:1"
  fi
  tag="d12_c1_tinygsm_${kind}"
  python -u -m scripts.chat_sft --model-tag=d12_c1 --output-tag="$tag" \
    --mixture="$mixture" --curriculum=hard_fine_tinygsm \
    --curriculum-seed=42 --scores-dir=results \
    --num-iterations=85 --batch-size=512 --device-batch-size=32 \
    --val-every=-1 --save-every=-1
  python -u -m scripts.evaluate --model "sft:$tag" \
    --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
  python -m scripts.record_experiment --run-id "$tag" \
    --hypothesis "Distinct TinyGSM examples help more than repeated examples" \
    --evaluation "results/$tag.json"
done
