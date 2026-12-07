#!/bin/bash
#SBATCH --job-name=DAH-code-ast
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=16:00:00
#SBATCH --output=code-ast-%j.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export OMP_NUM_THREADS=1
source .venv/bin/activate

base="${BASE_TAG:-d12_c1_codeparrot_ast}"
web_source="${WEB_SOURCE:-fineweb}"
code_source="${CODE_SOURCE:-codeparrot_ast}"
head_dim="${HEAD_DIM:-128}"
tag=${base}_hard_fine_tinygsm
python -m scripts.check_flops --depth=12 --head-dim="$head_dim"
python -u -m scripts.base_train \
  --depth=12 --head-dim="$head_dim" --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=2520 \
  --mixture="${web_source}:0.34,finemath:0.33,${code_source}:0.33" \
  --model-tag="$base"

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir=results \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1

data_flops=$(python -c 'import json, os, sys; print(json.load(open(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "data", sys.argv[1], "manifest.json"))).get("data_flops", 0))' "$web_source")
python -u -m scripts.evaluate --model "sft:$tag" \
  --data-flops "$data_flops" --output "results/$tag.json" \
  --save-outputs "results/${tag}_outputs.jsonl"
python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "Data or attention changes improve accuracy at matched FLOPs" \
  --evaluation "results/$tag.json"
