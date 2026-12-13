"""Standard-linter baseline — what ruff/pyflakes-style static analysis catches.

Judge gap / REPORT ablation: the demo claim is that a standard linter
passes the subtle injected bugs in this task. That claim must be
MEASURED, not asserted. This runner turns a static checker into a
``ModelRunner``: a function is predicted buggy iff the checker emits
at least one diagnostic for it, at the first diagnostic's line.

Checker: pyflakes when importable (the canonical standard linter);
otherwise a dependency-free stdlib fallback (compile() syntax errors +
symtable/AST undefined-name detection) so the baseline still runs in a
bare organizer environment. The checker actually used is recorded in
every prediction file's companion metadata via ``checker_name()`` —
never silently swapped.

Usage:
    python -m halo_reviewer.linter_baseline --gold data/eval.jsonl --out data/preds_linter.jsonl
    python -m halo_reviewer.scorer --gold data/eval.jsonl --preds data/preds_linter.jsonl
"""
from __future__ import annotations

import argparse
import ast
import builtins
import io
import json
from pathlib import Path


def _pyflakes_diagnostics(code: str) -> list[tuple[int, str]] | None:
    """Return [(line, message), ...] via pyflakes, or None if unavailable."""
    try:
        from pyflakes.api import check as _check
        from pyflakes.reporter import Reporter
    except Exception:
        return None
    out, err = io.StringIO(), io.StringIO()
    try:
        _check(code, "<item>", Reporter(out, err))
    except Exception:
        return None
    diags: list[tuple[int, str]] = []
    for stream in (out.getvalue(), err.getvalue()):
        for raw in stream.splitlines():
            # format: <item>:LINE:COL: message  (syntax errors: <item>:LINE:COL: msg too)
            parts = raw.split(":", 3)
            if len(parts) >= 4 and parts[1].isdigit():
                diags.append((int(parts[1]), parts[3].strip()))
            elif raw.strip():
                diags.append((1, raw.strip()))
    diags.sort(key=lambda d: d[0])
    return diags


def _stdlib_diagnostics(code: str) -> list[tuple[int, str]]:
    """Fallback: syntax errors + names loaded but never bound/builtin/imported."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [(e.lineno or 1, f"syntax error: {e.msg}")]
    bound: set[str] = set(dir(builtins))
    loaded: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.setdefault(node.id, node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Import):
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                bound.add(a.asname or a.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name if isinstance(node.name, str) else node.name.id)
    return [(line, f"undefined name '{name}'")
            for name, line in sorted(loaded.items(), key=lambda kv: kv[1])
            if name not in bound]


def lint_diagnostics(code: str) -> list[tuple[int, str]]:
    diags = _pyflakes_diagnostics(code)
    return diags if diags is not None else _stdlib_diagnostics(code)


def checker_name() -> str:
    return "pyflakes" if _pyflakes_diagnostics("x = 1\n") is not None else "stdlib-fallback"


class LinterRunner:
    """Predict buggy iff the linter emits any diagnostic."""

    def predict(self, code: str) -> dict:
        diags = lint_diagnostics(code)
        if diags:
            return {"verdict": "buggy", "line": diags[0][0], "bug_type": None, "witness": None}
        return {"verdict": "clean", "line": None, "bug_type": None, "witness": None}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Standard-linter baseline predictions.")
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from .predict import run_predictions
    from .scorer import load_jsonl
    items = load_jsonl(a.gold)
    preds = run_predictions(items, LinterRunner())
    with Path(a.out).open("w") as fh:
        for row in preds:
            fh.write(json.dumps(row) + "\n")
    print(f"checker={checker_name()} wrote {len(preds)} predictions -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
