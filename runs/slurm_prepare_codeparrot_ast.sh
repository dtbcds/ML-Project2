#!/bin/bash
#SBATCH --job-name=DAH-code-filter
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=prepare-code-filter-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

python -u -m scripts.prepare_data \
  --config="${DATA_CONFIG:-configs/data/codeparrot_ast.json}" --num-workers=4
