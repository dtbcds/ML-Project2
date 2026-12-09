#!/bin/bash
#SBATCH --job-name=DAH-sft-steps
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=sft-steps-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

tag=sft_ast_functions_steps
python -u -m scripts.chat_sft \
  --model-tag=d12_c1_codeparrot_ast --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=20
python -u -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json"
