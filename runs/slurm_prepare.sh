#!/bin/bash
#SBATCH --job-name=RN-prepare
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=prepare-%j.log
set -euo pipefail

cd "$HOME/projects/CS433-project2-LLM"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
if [ ! -f .venv/bin/activate ]; then
  uv sync --extra gpu
fi
source .venv/bin/activate

bash runs/proxy.sh prepare
