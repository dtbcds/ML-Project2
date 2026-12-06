#!/bin/bash
#SBATCH --job-name=DAH-curriculum
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%2
#SBATCH --output=curriculum-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

strategies=(random easy hard)
strategy="${strategies[$SLURM_ARRAY_TASK_ID]}"
tag="curriculum_$strategy"

python -u -m scripts.chat_sft --model-tag=proxy_c1 --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum="$strategy" --scores-dir=results \
  --num-iterations=-1 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=25

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H3: curriculum ordering improves accuracy on the same example pool" \
  --evaluation "results/$tag.json"
