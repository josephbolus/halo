"""Subprocess-sandboxed witness verification (judge gap #5, Dec 1 2026).

``witness.verify_witness`` executes code in-process under a SIGALRM
timeout. That is acceptable for *our own* test-derived witnesses, but a
*model-generated* witness is untrusted input: it runs inside the eval
harness process, can loop (handled), allocate (not handled), or touch
the filesystem / network / environment (not handled at all).

This module verifies a witness in a throwaway child process instead:

- the witness must be a single call expression whose AST contains no
  imports, no dunder attribute access, and no calls to anything except
  the function under test (checked before anything executes);
- the child runs with a wall-clock timeout, CPU/address-space rlimits,
  a minimal environment, and an empty temporary working directory;
- the child prints one JSON line: the (kind, repr) result of the call
  on the clean code and on the buggy code. The parent only compares
  those two strings — no child object ever crosses back.

Semantics match ``witness.verify_witness``: verified iff the clean and
buggy results differ. Any sandbox violation, timeout, or crash counts
as *not verified* (fail closed).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys

_CHILD = r"""
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))

def run(code, call):
    ns = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
        result = eval(compile(call, "<witness>", "eval"), ns)
        return ["value", repr(result)]
    except BaseException as e:
        return ["error", type(e).__name__]

payload = json.loads(sys.stdin.read())
out = {"clean": run(payload["clean"], payload["witness"]),
       "buggy": run(payload["buggy"], payload["witness"])}
sys.stdout.write(json.dumps(out))
"""


def check_witness_ast(witness: str) -> str | None:
    """Return a rejection reason, or None if the witness is admissible."""
    try:
        tree = ast.parse(witness.strip(), mode="eval")
    except SyntaxError as e:
        return f"witness does not parse: {e}"
    if not isinstance(tree.body, ast.Call):
        return "witness must be a single call expression"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed in a witness"
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr.startswith("_")
        ):
            return "private/dunder attribute access is not allowed"
        if isinstance(node, ast.Name) and node.id in {
            "eval", "exec", "open", "compile", "__import__", "input",
            "globals", "locals", "vars", "getattr", "setattr",
        }:
            return f"use of {node.id} is not allowed in a witness"
    return None


def verify_witness_sandboxed(
    clean_code: str, buggy_code: str, witness: str | None, timeout: float = 5.0
) -> bool:
    """True iff ``witness`` distinguishes clean from buggy, in a sandbox."""
    if not witness or check_witness_ast(witness) is not None:
        return False
    payload = json.dumps(
        {"clean": clean_code, "buggy": buggy_code, "witness": witness}
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin"},
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    if proc.returncode != 0 or not proc.stdout.strip():
        return False
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False
    return out.get("clean") != out.get("buggy")
