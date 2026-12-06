#!/bin/bash
#SBATCH --job-name=DAH-sft-followup
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --array=0-1%2
#SBATCH --output=sft-followup-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  tag=d12_c1_no_smoltalk_repeated
  mixture="gsm8k:8,mbpp:16,tinygsm:2"
else
  python -u -m scripts.prepare_data --config=configs/data/metamathqa10k.json
  tag=d12_c1_metamathqa10k
  mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa10k:1"
fi

python -u -m scripts.chat_sft --model-tag=d12_c1 --output-tag="$tag" \
  --mixture="$mixture" --curriculum=hard_fine_tinygsm \
  --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "SFT source composition changes math and code accuracy at fixed steps" \
  --evaluation "results/$tag.json"
