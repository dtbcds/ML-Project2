#!/bin/bash
#SBATCH --job-name=DAH-rl-pilot
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --array=4
#SBATCH --output=rl-pilot-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

python -u -m scripts.prepare_data --rl

if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  tag=rl_pilot_math
  math_tokens=2e7
  code_tokens=0
elif [ "$SLURM_ARRAY_TASK_ID" = 1 ]; then
  tag=rl_pilot_mixed
  math_tokens=1e7
  code_tokens=1e7
elif [ "$SLURM_ARRAY_TASK_ID" = 2 ]; then
  tag=rl_pilot_code
  math_tokens=0
  code_tokens=2e7
elif [ "$SLURM_ARRAY_TASK_ID" = 3 ]; then
  tag=rl_pilot_mixed40
  math_tokens=2e7
  code_tokens=2e7
else
  tag=rl_pilot_mixed60
  math_tokens=3e7
  code_tokens=3e7
fi

model_tag="${RL_MODEL_TAG:-d12_c1_hard_fine_tinygsm}"
tag="${RL_OUTPUT_TAG:-$tag}"
math_tokens="${RL_MATH_TOKENS:-$math_tokens}"
code_tokens="${RL_CODE_TOKENS:-$code_tokens}"
python -u -m scripts.chat_rl \
  --model-tag="$model_tag" --output-tag="$tag" \
  --math-tokens="$math_tokens" --code-tokens="$code_tokens"
python -u -m scripts.evaluate --model "rl:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Fixed RL improves lower-budget hybrid SFT accuracy" \
  --evaluation "results/$tag.json"
