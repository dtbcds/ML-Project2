#!/bin/bash
#SBATCH --job-name=DAH-var-scale
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --array=0-5%3
#SBATCH --output=var-scale-%A_%a.log
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
source .venv/bin/activate
mkdir -p results "$NANOCHAT_BASE_DIR"

# Arms 0-2 (control): the best recipe so far (sft_ast_functions -> rl_ast_functions_mixed40), re-run with SFT seeds
#   42, 43, 44. They measure how much a score moves with nothing changed (chat_rl has no seed option: the RL stage is
#   identical, so all the spread comes from the SFT data order and GPU nondeterminism).
# Arms 3-5 (SFT scale-up, seed 42, no step cap: one pass over the larger mixture; control is capped at 85 steps):
#   3 scale_code: TinyGSM 21K -> 300K problems          (more python_math-style data)
#   4 scale_math: + 100K GSM8K-derived MetaMathQA       (more math-style data)
#   5 scale_both: both
# Everything else (base model, curriculum, RL tokens) is unchanged.
case "$SLURM_ARRAY_TASK_ID" in
  0|1|2)
    seeds=(42 43 44)
    seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
    label="ctl_s${seed}"
    mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1"
    iters=85
    hypothesis="Control: the best recipe re-run with SFT seed ${seed} sets the run-to-run spread of every subset" ;;
  3)
    seed=42; label=scale_code; iters=-1
    mixture="gsm8k:4,mbpp:8,tinygsm_scale:1,smoltalk:1,magicoder_functions:1"
    hypothesis="Additive SFT data (TinyGSM 300K, uncapped steps) raises python_math and gsm8k_easy without costing the other family" ;;
  4)
    seed=42; label=scale_math; iters=-1
    mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1,metamath_scale:1"
    hypothesis="Additive SFT data (MetaMathQA GSM 100K, uncapped steps) raises gsm8k_easy and arithmetic without costing code" ;;
  5)
    seed=42; label=scale_both; iters=-1
    mixture="gsm8k:4,mbpp:8,tinygsm_scale:1,smoltalk:1,magicoder_functions:1,metamath_scale:1"
    hypothesis="Additive math and code SFT data together lift both families when SFT is not step-capped" ;;
esac
base=d12_c1_codeparrot_ast
sft="sft_ast_${label}"
rl="rl_ast_${label}_mixed40"

if ! ls "$NANOCHAT_BASE_DIR/base_checkpoints/$base"/model_*.pt >/dev/null 2>&1; then
  echo "The pretrained base $base is not in $NANOCHAT_BASE_DIR/base_checkpoints." >&2
  echo "Copy it from the teammate who trained it, or rebuild it: runs/slurm_prepare.sh, runs/slurm_prepare_codeparrot_ast.sh, then runs/slurm_rebuild_base.sh (pretraining ~2 h on an A100)." >&2
  exit 2
fi

# Data: everything the arms need is built once (the lock serializes parallel array tasks); unchanged sources are not rebuilt.
flock "$NANOCHAT_BASE_DIR/var_scale.lock" bash -c '
  set -euo pipefail
  python -u -m scripts.prepare_data --config=configs/data/baseline.json
  python -u -m scripts.prepare_data --config=configs/data/sft_targeted.json
  python -u -m scripts.prepare_data --rl
  [ -f results/scored_gsm8k.json ]   || python -u -m scripts.score_sft --source gsm8k --domain math
  [ -f results/scored_mbpp.json ]    || python -u -m scripts.score_sft --source mbpp --domain code
  [ -f results/scored_tinygsm.json ] || python -u -m scripts.score_sft --source tinygsm --domain code
'
if [ "$SLURM_ARRAY_TASK_ID" -ge 3 ]; then  # only the scale-up arms need the larger sources
  flock "$NANOCHAT_BASE_DIR/var_scale_big.lock" bash -c '
    set -euo pipefail
    python -u -m scripts.prepare_data --config=configs/data/sft_scale.json
    [ -f results/scored_tinygsm_scale.json ] || python -u -m scripts.score_sft --source tinygsm_scale --domain code
  '
fi

python -u -m scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
  --mixture="$mixture" --curriculum=hard_fine_tinygsm \
  --curriculum-seed="$seed" --scores-dir=results \
  --num-iterations="$iters" --batch-size=512 --device-batch-size=32 \
  --val-every=-1 --save-every=-1
python -u -m scripts.evaluate --model "sft:$sft" --output "results/$sft.json"

python -u -m scripts.chat_rl --model-tag="$sft" --output-tag="$rl" \
  --math-tokens=2e7 --code-tokens=2e7
python -u -m scripts.evaluate --model "rl:$rl" \
  --output "results/$rl.json" --save-outputs "results/${rl}_outputs.jsonl"

cat > "results/${rl}_settings.json" <<EOF
{"sft_seed": $seed, "base": "$base", "sft_mixture": "$mixture", "curriculum": "hard_fine_tinygsm",
 "sft_num_iterations": $iters, "rl_math_tokens": 2e7, "rl_code_tokens": 2e7}
EOF
python -m scripts.record_experiment --run-id "$rl" --hypothesis "$hypothesis" \
  --evaluation "results/$rl.json" --settings "results/${rl}_settings.json"

# raw generations and pass@16 of this arm, for the arithmetic / hack diagnosis (best effort: never fails the arm)
python -u -m scripts.dump_generations --model "sft:$sft" --model "rl:$rl" --samples=16 \
  --sample-subsets=arithmetic,gsm8k_easy,python_math,mbpp_easy --output-dir=results/generations || true
