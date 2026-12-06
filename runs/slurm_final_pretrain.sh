#!/bin/bash
#SBATCH --job-name=DAH-final-pre
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=final-pretrain-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

python -u -m scripts.base_train \
  --depth=12 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=7200 \
  --save-every=2400 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot:0.33" \
  --model-tag=d12_final_c1
