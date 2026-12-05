"""Rule-based selection of Python source files from the CodeParrot catalog."""

import ast


def python_functions(document, record):
    if not 100 <= len(document) <= 20000:
        return False
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
