#!/bin/bash
#SBATCH --job-name=DAH-sft-target
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=0-2%2
#SBATCH --output=sft-target-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results "$NANOCHAT_BASE_DIR"
flock "$NANOCHAT_BASE_DIR/sft_targeted.lock" \
  python -u -m scripts.prepare_data --config configs/data/sft_targeted.json

case "$SLURM_ARRAY_TASK_ID" in
  0) label=functions
     mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" ;;
  1) label=multistep
     mixture="gsm8k:2,gsm8k_multistep:4,mbpp:8,tinygsm:1,smoltalk:1" ;;
  2) label=combined
     mixture="gsm8k:2,gsm8k_multistep:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" ;;
esac
sft="sft_ast_${label}"
rl="rl_ast_${label}_mixed40"

python -u -m scripts.chat_sft --model-tag=d12_c1_codeparrot_ast --output-tag="$sft" \
  --mixture="$mixture" --curriculum=hard_fine_tinygsm \
  --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "Task-focused catalog SFT selection improves code or multistep math after matched RL" \
  --evaluation "results/$rl.json"
