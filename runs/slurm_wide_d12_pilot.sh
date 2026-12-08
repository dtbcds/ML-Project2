#!/bin/bash
#SBATCH --job-name=DAH-wide-d12
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --output=wide-d12-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

base=d12_w1024_ast
sft=sft_d12_w1024_ast_functions
rl=rl_d12_w1024_ast_functions_mixed40

# 12 layers x aspect ratio 80 rounds to width 1024 with head dimension 128.
python -m scripts.plan_budget --depth=12 --aspect-ratio=80 \
  --pretrain-tokens=1468006400 --sft-steps=85 \
  --rl-math-tokens=2e7 --rl-code-tokens=2e7
python -m scripts.check_flops --depth=12 --aspect-ratio=80

python -u -m scripts.base_train \
  --depth=12 --aspect-ratio=80 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=16 --num-iterations=2800 \
  --save-every=1400 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot_ast:0.33" \
  --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=16 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "Wider d12 improves math and code at about 2e18 lineage FLOPs" \
  --evaluation "results/$rl.json"
