#!/bin/bash
#SBATCH --job-name=RN-baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=baseline-%j.log
set -euo pipefail

cd "$HOME/projects/CS433-project2-LLM"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1

bash runs/baseline.sh
source .venv/bin/activate
python -u -m scripts.evaluate --model sft:d12_baseline \
  --save-outputs results/d12_baseline_outputs.jsonl
python -m scripts.record_experiment --run-id baseline \
  --hypothesis "official baseline" --evaluation results/d12_baseline.json
