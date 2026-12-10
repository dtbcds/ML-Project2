#!/bin/bash
#SBATCH --job-name=DAH-more-core
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=0-1
#SBATCH --output=more-core-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

case "$SLURM_ARRAY_TASK_ID" in
  0) label=control
     mixture="gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2,magicoder_functions:2" ;;
  1) label=target
     mixture="gsm8k:12,mbpp:32,tinygsm:2,smoltalk:2,magicoder_functions:2" ;;
esac
sft="sft_ast_more_core_$label"
rl="rl_ast_more_core_${label}_mixed40"

python -u -m scripts.chat_sft --model-tag=d12_c1_codeparrot_ast \
  --output-tag="$sft" --mixture="$mixture" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=121 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
