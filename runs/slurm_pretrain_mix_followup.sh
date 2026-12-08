#!/bin/bash
#SBATCH --job-name=DAH-pretrain-mix
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=0-1
#SBATCH --output=pretrain-mix-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

case "$SLURM_ARRAY_TASK_ID" in
  0) label=math50; mixture="fineweb:0.20,finemath:0.50,codeparrot_ast:0.30" ;;
  1) label=code50; mixture="fineweb:0.20,finemath:0.30,codeparrot_ast:0.50" ;;
esac
base="d12_${label}_ast"
sft="sft_${label}_ast_functions"
rl="rl_${label}_ast_functions_mixed40"

python -u -m scripts.base_train \
  --depth=12 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=2520 \
  --mixture="$mixture" --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "Matched math or code pretraining mix improves the function-SFT RL lineage" \
  --evaluation "results/$rl.json"
