#!/bin/bash
#SBATCH --job-name=DAH-rebuild-base
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=16:00:00
#SBATCH --output=rebuild-base-%j.log
set -euo pipefail

# Only if the pretrained base d12_c1_codeparrot_ast is not available (see runs/slurm_preflight.sh): the pretraining step
# of runs/slurm_codeparrot_ast.sh with exactly the same arguments, without its SFT/evaluation tail.
# Order: runs/slurm_prepare.sh, runs/slurm_prepare_codeparrot_ast.sh (data + tokenizer), then this job.
# GPU training is not bit-for-bit reproducible, so this is a new draw of the same recipe, not the original weights.

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source .venv/bin/activate

base="${BASE_TAG:-d12_c1_codeparrot_ast}"
if ls "$NANOCHAT_BASE_DIR/base_checkpoints/$base"/model_*.pt >/dev/null 2>&1; then
  echo "$base already exists in $NANOCHAT_BASE_DIR/base_checkpoints, nothing to do"
  exit 0
fi
python -m scripts.check_flops --depth=12 --head-dim=128
python -u -m scripts.base_train \
  --depth=12 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=2520 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot_ast:0.33" \
  --model-tag="$base"
