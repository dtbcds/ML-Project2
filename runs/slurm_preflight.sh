#!/bin/bash
#SBATCH --job-name=DAH-preflight
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=preflight-%j.log
set -uo pipefail

# Read-only inventory of what exists in $NANOCHAT_BASE_DIR and results/, so that the next jobs
# (runs/slurm_dump_generations.sh, runs/slurm_variance_scale.sh) can be planned. It changes nothing.

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
source .venv/bin/activate

echo "== repository"
git rev-parse --abbrev-ref HEAD 2>/dev/null || true
git log --oneline -n 3 2>/dev/null || true

echo; echo "== environment"
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY

echo; echo "== $NANOCHAT_BASE_DIR"
ls -1 "$NANOCHAT_BASE_DIR" 2>/dev/null || echo "(missing)"

for kind in base_checkpoints chatsft_checkpoints chatrl_checkpoints; do
  echo; echo "== $kind (tag: saved steps)"
  if [ -d "$NANOCHAT_BASE_DIR/$kind" ]; then
    for dir in "$NANOCHAT_BASE_DIR/$kind"/*/; do
      tag=$(basename "$dir")
      steps=$(ls "$dir" 2>/dev/null | sed -n 's/^model_0*\([0-9]*\)\.pt$/\1/p' | sort -n | tr '\n' ' ')
      echo "$tag: ${steps:-(no model files)}"
    done
  else
    echo "(missing)"
  fi
done

echo; echo "== built data sources"
for kind in data data/sft data/rl; do
  echo "-- $kind"
  ls -1 "$NANOCHAT_BASE_DIR/$kind" 2>/dev/null || echo "(missing)"
done

echo; echo "== tokenizer"
ls -la "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null || echo "(missing)"

echo; echo "== results/ (scored files are needed by the SFT curriculum)"
ls -la results/scored_*.json 2>/dev/null || echo "(no scored_*.json)"

echo; echo "== key checkpoints for the next jobs (OK / MISSING)"
check() { if ls "$NANOCHAT_BASE_DIR/$1/$2"/model_*.pt >/dev/null 2>&1; then echo "OK       $1/$2"; else echo "MISSING  $1/$2"; fi; }
check base_checkpoints d12_c1_codeparrot_ast
check chatsft_checkpoints sft_ast_functions
check chatrl_checkpoints rl_ast_functions_mixed40
check chatrl_checkpoints rl_ast_functions_extend_200m
check chatrl_checkpoints rl_codeparrot_ast_mixed40
for s in 100 500 1052; do
  if ls "$NANOCHAT_BASE_DIR/chatrl_checkpoints/rl_codeparrot_ast_mixed40" 2>/dev/null | grep -Eq "^model_0*$s\.pt$"; then
    echo "OK       chatrl_checkpoints/rl_codeparrot_ast_mixed40 step $s"
  else
    echo "MISSING  chatrl_checkpoints/rl_codeparrot_ast_mixed40 step $s"
  fi
done
check chatsft_checkpoints d12_c1_hard_fine_tinygsm

echo; echo "== disk"
df -h "$NANOCHAT_BASE_DIR" 2>/dev/null | tail -n 2
