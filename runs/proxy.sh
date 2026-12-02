#!/bin/bash
# Run from the repository root after `uv sync --extra gpu`.
# Prepare once; later proxy jobs reuse the data and tokenizer. Baseline is optional.
set -euo pipefail

case "${1:-}" in
  prepare)
    python -m scripts.prepare_data --config configs/data/baseline.json
    python -m scripts.prepare_data --config configs/data/example_math_code.json \
      --only finemath,codeparrot,metamathqa
    if [ ! -f "${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/tokenizer/tokenizer.pkl" ]; then
      python -m scripts.tok_train
    fi
    for source in fineweb finemath codeparrot; do
      python -m scripts.audit_data --kind pretrain --source "$source"
    done
    for source in gsm8k mbpp metamathqa tinygsm smoltalk; do
      python -m scripts.audit_data --kind sft --source "$source"
    done
    exit 0
    ;;
  C0) mixture="fineweb:1" ;;
  C1) mixture="fineweb:0.34,finemath:0.33,codeparrot:0.33" ;;
  C2) mixture="fineweb:0.15,finemath:0.65,codeparrot:0.20" ;;
  C3) mixture="fineweb:0.15,finemath:0.20,codeparrot:0.65" ;;
  C4) mixture="finemath:0.50,codeparrot:0.50" ;;
  *) echo "Usage: bash runs/proxy.sh prepare|C0|C1|C2|C3|C4" >&2; exit 2 ;;
esac

id="${1,,}"
tag="proxy_${id}"
mkdir -p results

# Identical architecture, token budget, SFT data, and checkpoint schedule.
python -m scripts.base_train \
  --depth=6 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 --device-batch-size=32 --num-iterations=500 \
  --save-every=125 --mixture="$mixture" --model-tag="$tag"

python -m scripts.chat_sft \
  --model-tag="$tag" --output-tag="$tag" \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --num-iterations=85 --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=25

python -m scripts.evaluate --model "sft:$tag" \
  --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl"

python -m scripts.record_experiment --run-id "$tag" \
  --hypothesis "H1: domain-specific pretraining improves accuracy at equal compute" \
  --evaluation "results/$tag.json"
