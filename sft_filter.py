"""Select catalog SFT examples that match the weak validation tasks."""

import ast


def magicoder_functions(conversation, record):
    answer = conversation["messages"][-1]["content"].strip()
    if answer.startswith("```python\n") and answer.endswith("\n```"):
        code = answer[len("```python\n"):-len("\n```")]
    else:
        code = answer
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body)


def gsm8k_multistep(conversation, record):
    parts = conversation["messages"][-1]["content"]
    return sum(part["type"] == "python" for part in parts) >= 3
