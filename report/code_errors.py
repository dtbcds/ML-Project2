"""Classify saved code by syntax and interface without executing generated programs."""
from pathlib import Path
import ast, json
from collections import Counter
root = Path(__file__).resolve().parents[1]
items = {x["id"]: x for x in map(json.loads, (root/"data/val/code_val.jsonl").read_text(encoding="utf8").splitlines())}
for name in ["rl_codeparrot_ast_mixed40","rl_ast_functions_mixed40"]:
    rows = {x["id"]: x for x in map(json.loads,(root/"results"/(name+"_outputs.jsonl")).read_text(encoding="utf8").splitlines())}
    counts = Counter()
    for key,item in items.items():
        row = rows[key]
        if row["correct"]:
            group = "passed"
        else:
            try:
                tree = ast.parse(row["extracted"])
            except SyntaxError:
                group = "syntax"
            else:
                group = "defined" if any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==item["entry_point"] for n in tree.body) else "missing"
        counts[item["subset"],group] += 1
    print(name,counts)
