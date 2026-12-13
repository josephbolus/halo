"""Repo-own-test oracle (queue #-1 pilot, Dec 1).

The probe-derived tests in real_corpus are a weak oracle: they rarely
exercise exact boundaries, so boundary mutations (off_by_one) survive.
A repo's OWN test suite is the stronger oracle the judge prescribed —
but only the subset that fits this corpus's contract can be used:

- plain ``assert`` statements (no fixtures, no context managers, no
  multi-statement test bodies, no setup variables);
- the assert directly calls the target function (bare name or
  attribute, e.g. ``assert take(2, xs) == [1, 2]``);
- the assert PASSES on the clean snippet, checked per-assert before
  use — anything referencing test-local state fails closed (NameError
  on the clean code) and is dropped.

Kept asserts are in exactly the string format ``inject_bugs`` already
consumes, so the kill gate is unchanged: a mutation counts only if it
fails at least one test, derived or repo-own.
"""
from __future__ import annotations

import ast
from pathlib import Path

from .runner import passes_all

MAX_ASSERT_LEN = 220
MAX_PER_NAME = 40


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                names.add(n.func.id)
            elif isinstance(n.func, ast.Attribute):
                names.add(n.func.attr)
    return names


def extract_repo_asserts(repo_dir: Path) -> dict[str, list[str]]:
    """Map called-name -> assert strings from the repo's test files."""
    out: dict[str, list[str]] = {}
    test_files = [p for p in sorted(repo_dir.rglob("*.py"))
                  if p.name.startswith("test") or "tests" in p.parts]
    for py in test_files:
        try:
            tree = ast.parse(py.read_text(errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            src = ast.unparse(node)
            if len(src) > MAX_ASSERT_LEN or "\n" in src:
                continue
            for name in _called_names(node.test):
                bucket = out.setdefault(name, [])
                if src not in bucket and len(bucket) < MAX_PER_NAME:
                    bucket.append(src)
    return out


def valid_repo_tests(snippet: str, asserts: list[str],
                     cap: int = 12) -> list[str]:
    """Keep only asserts that pass on the clean snippet (fail closed)."""
    kept: list[str] = []
    for a in asserts:
        if passes_all(snippet, [a]):
            kept.append(a)
        if len(kept) >= cap:
            break
    return kept
