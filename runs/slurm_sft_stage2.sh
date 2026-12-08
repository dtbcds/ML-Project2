#!/bin/bash
#SBATCH --job-name=DAH-sft-stage2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=0-2
#SBATCH --output=sft-stage2-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results "$NANOCHAT_BASE_DIR"
flock "$NANOCHAT_BASE_DIR/sft_stage2.lock" \
  python -u -m scripts.prepare_data --config configs/data/sft_stage2.json

case "$SLURM_ARRAY_TASK_ID" in
  0) label=short_math
     mixture="gsm8k:2,gsm8k_short:8,mbpp:8,tinygsm:0.25,smoltalk:0.25" ;;
  1) label=functions
     mixture="gsm8k:1,mbpp:24,magicoder_late:1,tinygsm:0.25,smoltalk:0.25" ;;
  2) label=short_mixed
     mixture="gsm8k:2,gsm8k_short:8,mbpp:16,magicoder_late:1,tinygsm:0.25,smoltalk:0.25" ;;
esac
sft="sft_ast_stage2_${label}"
rl="rl_ast_stage2_${label}_mixed40"

python -u -m scripts.chat_sft --source=sft --model-tag=sft_ast_stage1_75 \
  --output-tag="$sft" --mixture="$mixture" --curriculum=none \
  --num-iterations=10 --batch-size=512 --device-batch-size=32 \
  --init-lr-frac=0.1 --warmdown-ratio=1 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "A focused final SFT stage improves short math or general Python after fixed RL" \
  --evaluation "results/$rl.json"
