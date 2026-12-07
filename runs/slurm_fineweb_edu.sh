#!/bin/bash
#SBATCH --job-name=DAH-web-edu
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --output=web-edu-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export HF_HOME="$NANOCHAT_BASE_DIR/hf_cache"
export OMP_NUM_THREADS=1
source .venv/bin/activate

uv pip install --python .venv/bin/python 'transformers==4.44.2'
python -u -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
python -u web_filter.py
python -u -m scripts.prepare_data --config results/fineweb_edu_config.json --num-workers=4
