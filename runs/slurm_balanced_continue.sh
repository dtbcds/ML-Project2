#!/bin/bash
#SBATCH --job-name=DAH-balanced-cont
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --output=balanced-cont-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

base=d12_c1_ast_cont2200
sft=sft_ast_cont2200_functions
rl=rl_ast_cont2200_functions_mixed40

# About 0.89e18 additional pretraining FLOPs; the parent ledger is inherited.
python -u -m scripts.base_train \
  --init-from=d12_c1_codeparrot_ast --model-tag="$base" \
  --num-iterations=2200 --batch-size=512 --device-batch-size=32 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot_ast:0.33" \
  --warmup-steps=0 --warmdown-ratio=1 --final-lr-frac=0.5 \
  --embedding-lr=0.03 --unembedding-lr=0.0008 \
  --matrix-lr=0.002 --scalar-lr=0.05 --weight-decay=0 \
  --save-every=1100

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "Longer balanced AST pretraining improves the matched SFT and RL result" \
  --evaluation "results/$rl.json"
