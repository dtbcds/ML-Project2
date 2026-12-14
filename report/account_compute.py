"""Estimate compute for observed training branches. Run from the repository."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
records = {p.stem: json.loads(p.read_text(encoding="utf8"))["evaluation"]["budget"]
           for p in (root / "experiments").glob("*.json")}
for p in (root / "results").glob("*.json"):
    if p.stem.startswith(("sft_", "rl_")) and "_step" not in p.stem:
        records[p.stem] = json.loads(p.read_text())["budget"]
records["sft_ast_functions_steps"] = json.loads((root / "results/sft_ast_functions_steps.json").read_text())["budget"]
best = "rl_ast_functions_mixed40"
ast = "d12_c1_codeparrot_ast_hard_fine_tinygsm"
# One endpoint per independently trained base, using a descendant's ledger.
bases = """baseline proxy_c0 proxy_c1 proxy_c2 proxy_c3 d12_c1_random
d12_c2_hard_fine_tinygsm d12_final_c1_random d12_c1_decay20_hard_fine_tinygsm
d12_c1_codeparrot_ast8_hard_fine_tinygsm d12_c1_ast_fineweb_edu_hard_fine_tinygsm
d12_c1_ast_head64_hard_fine_tinygsm d12_c1_ast_webquality_hard_fine_tinygsm
d14_c1_ast_hard_fine_tinygsm d16_thin_c1_hard_fine_tinygsm
sft_math50_ast_functions sft_code50_ast_functions sft_d12_w1024_ast_functions
sft_d12_w896_full_ast_functions""".split() + [ast]
stages = {"pretrain": {}, "sft": {}, "rl": {}}
def add(stage, name, parent=None):
    key = stage + "_flops"
    value = records[name][key] - (records[parent][key] if parent else 0)
    assert value > 0
    stages[stage][name] = value
for name in bases:
    add("pretrain", name)
add("pretrain", "sft_ast_cont2200_functions", ast)
for name in sorted(records):
    if name.startswith("rl_"):
        if name.startswith(("rl_ast_functions_blend", "rl_ast_functions_random", "rl_ast_functions_task", "rl_ast_functions_weighted")):
            continue  # weight diagnostics, no training
        add("rl", name, best if "_extend_" in name else None)
    else:
        parent = None
        if name.startswith("postrl_"):
            parent = best
        elif name.endswith("polish10"):
            parent = "d12_c1_hard_fine_tinygsm"
        elif name.startswith("sft_ast_stage2"):
            parent = "sft_ast_stage1_75"
        add("sft", name, parent)
totals = {k: sum(v.values()) for k, v in stages.items()}
summary = dict(totals, total=sum(totals.values()), exploration=sum(totals.values())-records[best]["total_flops"])
print({k: len(v) for k,v in stages.items()}, summary)
Path(__file__).with_name("compute.json").write_text(json.dumps(dict(summary=summary, stages=stages), indent=2))
