#!/bin/bash
#SBATCH --job-name=DAH-d12-pre
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=scale-pretrain-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

case "${PROFILE:-c1}" in
  c1) mixture="fineweb:0.34,finemath:0.33,codeparrot:0.33" ;;
  c2) mixture="fineweb:0.15,finemath:0.65,codeparrot:0.20" ;;
  *) echo "PROFILE must be c1 or c2" >&2; exit 2 ;;
esac
tag="d12_${PROFILE:-c1}"

python -u -m scripts.base_train \
  --depth=12 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=2520 \
  --mixture="$mixture" --model-tag="$tag"
