"""Execution-verified counterexample (witness) support.

A witness is a call expression extracted from a corpus assert test, e.g.
``reverse_words("a b")`` from ``assert reverse_words("a b") == "b a"``.
It *proves* a bug when evaluating it on clean vs buggy code yields
different results (value repr or exception type). Verification reuses
runner's SIGALRM timeout, so a looping mutation cannot hang the check.
"""
from __future__ import annotations
import ast
from .runner import _exec_with_timeout

def extract_call(test: str) -> str | None:
    try:
        tree = ast.parse(test)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            return ast.unparse(node)
    return None

def _eval(code: str, call: str):
    ns: dict = {}
    try:
        _exec_with_timeout(code, ns)
        _exec_with_timeout(f"__result__ = ({call})", ns)
        return ("value", repr(ns.get("__result__")))
    except Exception as e:  # includes timeout
        return ("error", type(e).__name__)

def verify_witness(clean_code: str, buggy_code: str, witness: str | None) -> bool:
    if not witness:
        return False
    return _eval(clean_code, witness) != _eval(buggy_code, witness)

def find_witness(clean_code: str, buggy_code: str, tests: list[str]) -> str | None:
    """First test-derived call that distinguishes clean from buggy."""
    for test in tests:
        call = extract_call(test)
        if call and verify_witness(clean_code, buggy_code, call):
            return call
    return None
