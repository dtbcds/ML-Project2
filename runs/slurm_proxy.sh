#!/bin/bash
#SBATCH --job-name=RN-proxy
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --array=0,2,3%2
#SBATCH --output=proxy-%A_%a.log
set -euo pipefail

cd "$HOME/projects/CS433-project2-LLM"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

bash runs/proxy.sh "C${SLURM_ARRAY_TASK_ID}"
