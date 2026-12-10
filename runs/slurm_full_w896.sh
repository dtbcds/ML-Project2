#!/bin/bash
#SBATCH --job-name=DAH-full-w896
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=3-00:00:00
#SBATCH --output=full-w896-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results

base=d12_w896_full_ast
sft=sft_d12_w896_full_ast_functions
rl=rl_d12_w896_full_ast_functions_mixed40

python - <<'PY'
from scripts.plan_budget import cost

plan = {
    "models": {"policy": {"depth": 12, "aspect_ratio": 72}},
    "train": [
        {"model": "policy", "steps": 5400, "batch_size": 512},
        {"model": "policy", "stage": "sft", "steps": 85, "batch_size": 512},
        {"model": "policy", "stage": "rl", "math_tokens": 2e7, "code_tokens": 2e7},
    ],
}
total = cost(plan)["total"]
print(f"Planned training FLOPs: {total:.3e} / 3.000e18")
assert total < 3e18, "Planned run exceeds the challenge budget"
PY

python -u -m scripts.base_train \
  --depth=12 --aspect-ratio=72 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=16 --num-iterations=5400 \
  --save-every=1350 \
  --mixture="fineweb:0.34,finemath:0.33,codeparrot_ast:0.33" \
  --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=16 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" \
  --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
