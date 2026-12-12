#!/bin/bash
#SBATCH --job-name=DAH-gen-dump
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=gen-dump-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results/generations

# Raw generations (calculator calls included) and T=1 pass@16 of the checkpoints behind the main results.
# Override the list with MODELS="rl:tag sft:tag2:85 ..."; a model that is not on disk is reported and skipped.
default_models="sft:sft_ast_functions rl:rl_ast_functions_mixed40 rl:rl_ast_functions_extend_200m \
rl:rl_codeparrot_ast_mixed40:100 rl:rl_codeparrot_ast_mixed40:500 rl:rl_codeparrot_ast_mixed40:1052 \
sft:d12_c1_hard_fine_tinygsm rl:rl_ast_math40"
models="${MODELS:-$default_models}"

args=()
for m in $models; do args+=(--model "$m"); done

python -u -m scripts.dump_generations "${args[@]}" \
  --samples=16 --sample-subsets=arithmetic,gsm8k_easy,python_math,mbpp_easy \
  --output-dir=results/generations
