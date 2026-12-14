#!/bin/bash
# From the repository root on Linux. Use PACKAGE_ONLY=1 with the original cache to skip training.
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-cs433}"
NPROC="${NPROC:-1}"
out="${SUBMISSION_DIR:-submission}"
base=d12_c1_codeparrot_ast
sft=sft_ast_functions
rl=rl_ast_functions_mixed40
if [[ -e "$out" ]]; then
    echo "Choose a new SUBMISSION_DIR to preserve $out" >&2
    exit 1
fi
uv sync --frozen --extra gpu
source .venv/bin/activate
mkdir -p "$NANOCHAT_BASE_DIR"
export NANOCHAT_BASE_DIR="$(cd "$NANOCHAT_BASE_DIR" && pwd)"
work="$(mktemp -d "$NANOCHAT_BASE_DIR/rebuild.XXXXXXXX")"
echo "Evaluation records and curriculum scores: $work"
launch() {
    local module="$1"
    shift
    if (( NPROC > 1 )); then
        torchrun --standalone --nproc_per_node="$NPROC" -m "$module" -- "$@"
    else
        python -m "$module" "$@"
    fi
}
if [[ "${PACKAGE_ONLY:-0}" == 0 ]]; then
    python -m scripts.prepare_data --config configs/data/baseline.json
    python -m scripts.prepare_data --config configs/data/example_math_code.json --only finemath
    python -m scripts.prepare_data --config configs/data/codeparrot_ast.json --num-workers=4
    python -m scripts.prepare_data --config configs/data/sft_targeted.json --only magicoder_functions
    python -m scripts.prepare_data --rl
    python -m scripts.tok_train
    # score_sft writes to ./results. Keep the checked-in evaluation records untouched.
    (
        export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
        cd "$work"
        python -m scripts.score_sft --source gsm8k --domain math
        python -m scripts.score_sft --source mbpp --domain code
        python -m scripts.score_sft --source tinygsm --domain code
    )
    launch scripts.base_train --model-tag="$base" --depth=12 --head-dim=128 \
        --max-seq-len=1024 --window-pattern=L --batch-size=512 --device-batch-size=32 \
        --num-iterations=2520 --mixture=fineweb:0.34,finemath:0.33,codeparrot_ast:0.33
    launch scripts.chat_sft --model-tag="$base" --output-tag="$sft" \
        --mixture=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_functions:1 \
        --curriculum=hard_fine_tinygsm --curriculum-seed=42 --scores-dir="$work/results" \
        --num-iterations=85 --batch-size=512 --device-batch-size=32 --val-every=-1 --save-every=-1
    launch scripts.chat_rl --model-tag="$sft" --output-tag="$rl" --math-tokens=2e7 --code-tokens=2e7
fi
launch scripts.evaluate --model "rl:$rl" --output "$work/model.json" --save-outputs "$work/model.jsonl"
python -m scripts.make_submission --model "rl:$rl" --runner runs/experiment.sh --out "$out"
python - "$out" <<'PY'
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
manifest = json.loads((out/'data_manifest.json').read_text())
if manifest['problems']:
    raise SystemExit(manifest['problems'])
path = out/'data_card.json'
card = json.loads(path.read_text())
card['team'] = os.environ.get('TEAM_NAME', 'CS-433 Functions and RL')
card['notes'] = ('Catalog sources with the standard deduplication and overlap filters. '
                 'Rule-based selection only. SFT repetitions are subject to the 85-update cap. '
                 'Hard-first thirds on GSM8K, MBPP and TinyGSM with descending scores within TinyGSM. '
                 'Fixed RL problems, 20M tokens per domain.')
notes = {
    'pretrain': {'fineweb':'34% general text and tokenizer corpus.',
                 'finemath':'33% math text for numerical reasoning.',
                 'codeparrot_ast':'33% Python, 100-20000 characters, parseable with a function definition.'},
    'sft': {'gsm8k':'Four repetitions for math with calculator calls.',
            'mbpp':'Eight repetitions for general Python functions.',
            'tinygsm':'One repetition, 21000 training examples for math in Python.',
            'smoltalk':'One repetition, 46000 training examples for conversational prompts.',
            'magicoder_functions':'One repetition of Python answers with a top-level function for MBPP transfer.'},
    'rl': {'gsm8k':'Fixed math reward problems.', 'mbpp':'Fixed general code reward problems.',
           'tinygsm':'Fixed mathematical Python reward problems.'}}
if {(s['kind'], s['name']) for s in card['sources']} != {(k,n) for k in notes for n in notes[k]}:
    raise SystemExit('Unexpected training sources. Check data_manifest.json.')
for source in card['sources']:
    source['how_used'] = notes[source['kind']][source['name']]
for source in manifest['sources']:
    print(source['kind'], source['name'], source['counts'])
path.write_text(json.dumps(card, indent=2)+'\n')
PY
launch scripts.evaluate --submission "$out" --output "$work/packaged.json"
python - "$work" <<'PY'
import json, sys
from pathlib import Path
a,b = [json.loads((Path(sys.argv[1])/name).read_text()) for name in ('model.json','packaged.json')]
if not b['budget']['within_budget'] or b['summary']['inference_tokens_per_problem']['over_allowance']:
    raise SystemExit('Compute or inference limit exceeded')
if a['summary']['subsets'] != b['summary']['subsets'] or a['budget']['total_flops'] != b['budget']['total_flops']:
    raise SystemExit('Packaged scores or compute differ from the source checkpoint')
print('Verified packaged validation score:', b['summary']['final_score'])
PY
