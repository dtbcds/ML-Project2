#!/bin/bash
#SBATCH --job-name=DAH-code-rep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=0-1%2
#SBATCH --output=code-rep-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

bases=(d12_c1 d12_c1_codeparrot_ast)
labels=(raw ast)
base=${bases[$SLURM_ARRAY_TASK_ID]}
label=${labels[$SLURM_ARRAY_TASK_ID]}
sft=sft_c1_${label}_seed43
rl=rl_c1_${label}_seed43_mixed40

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=43 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$rl" \
  --hypothesis "CodeParrot filtering improves RL accuracy across SFT seeds" \
  --evaluation "results/$rl.json"
