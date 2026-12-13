"""Git-history regression-commit harvester (judge's outside-the-box move).

Mines a local clone of a permissively-licensed repo for real historical
bugs, in exactly The Reviewer's schema:

- a commit is a *bug-fix candidate* when its message signals a fix
  (fix/bug/regression/...) or it touches a test file, AND it changes
  exactly one function in exactly one non-test ``.py`` file;
- pre-fix function source = buggy code, post-fix = clean reference,
  first differing line inside the function = ``bug_line``, the commit
  message's first line = grounded explanation;
- commits that change one function but carry no fix signal become
  *hard-negative candidates*: the post-change function is real-world
  clean code that merely looks edited.

Candidates are NOT dataset items yet. Each carries ``verified: False``
until a regression test (from the same commit, when present) or a
witness execution proves buggy != clean; promotion into train/eval is
a separate, deliberate step that must also respect the OOD freeze and
the train/eval source-disjointness rule. Harvesting itself is pure
local git + ast work: zero GPU, zero spend, runs pre-acceptance.

Usage:
    python -m halo_reviewer.harvest --repo /path/to/clone \
        --out data/harvest_<repo>.json [--max-commits 2000]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path

FIX_RE = re.compile(
    r"\b(fix|fixes|fixed|bug|regression|incorrect|wrong|broken|crash|error)\b",
    re.IGNORECASE,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, errors="replace", timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {proc.stderr[:200]}")
    return proc.stdout


def _is_test_path(path: str) -> bool:
    parts = Path(path).parts
    name = Path(path).name
    return (
        "tests" in parts or "test" in parts
        or name.startswith("test_") or name.endswith("_test.py")
    )


def _functions(source: str) -> dict[str, str]:
    """Top-level function name -> its source segment ({} if unparseable)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    out: dict[str, str] = {}
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno - 1
            end = node.end_lineno or node.lineno
            out[node.name] = "".join(lines[start:end])
    return out


def _first_diff_line(before: str, after: str) -> int:
    a, b = before.splitlines(), after.splitlines()
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i + 1
    return min(len(a), len(b)) + 1


def harvest(repo: Path, max_commits: int = 2000) -> list[dict]:
    repo = Path(repo)
    log = _git(
        repo, "log", "--reverse", "--format=%H%x1f%s", f"-n{max_commits + 1}",
    ).strip().splitlines()
    commits = [line.split("\x1f", 1) for line in log if "\x1f" in line]
    candidates: list[dict] = []
    for idx in range(1, len(commits)):
        sha, subject = commits[idx]
        parent = commits[idx - 1][0]
        try:
            changed = _git(
                repo, "diff", "--name-only", parent, sha
            ).splitlines()
        except RuntimeError:
            continue
        py_changed = [p for p in changed if p.endswith(".py")]
        src_changed = [p for p in py_changed if not _is_test_path(p)]
        if len(src_changed) != 1:
            continue
        path = src_changed[0]
        try:
            before_src = _git(repo, "show", f"{parent}:{path}")
            after_src = _git(repo, "show", f"{sha}:{path}")
        except RuntimeError:
            continue
        before_fns, after_fns = _functions(before_src), _functions(after_src)
        common = [
            name for name in before_fns
            if name in after_fns and before_fns[name] != after_fns[name]
        ]
        if len(common) != 1:
            continue
        name = common[0]
        has_test_change = any(_is_test_path(p) for p in changed)
        is_fix = bool(FIX_RE.search(subject)) or has_test_change
        base = {
            "source_id": f"{repo.name}:{name}@{sha[:10]}",
            "repo": repo.name,
            "commit": sha,
            "function": name,
            "path": path,
            "subject": subject,
            "has_test_change": has_test_change,
            "verified": False,
        }
        if is_fix:
            candidates.append({
                **base,
                "kind": "bugfix",
                "status": "buggy",
                "code": before_fns[name],
                "clean_code": after_fns[name],
                "bug_type": "real_history",
                "bug_line": _first_diff_line(before_fns[name], after_fns[name]),
                "explanation": subject,
            })
        else:
            candidates.append({
                **base,
                "kind": "refactor",
                "status": "clean",
                "code": after_fns[name],
                "clean_code": None,
                "bug_type": "hard_negative",
                "bug_line": None,
                "explanation": f"Non-fix single-function change: {subject}",
            })
    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Harvest real bug-fix commits.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-commits", type=int, default=2000)
    args = parser.parse_args(argv)
    cands = harvest(Path(args.repo), max_commits=args.max_commits)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for c in cands:
            fh.write(json.dumps(c) + "\n")
    bugs = sum(1 for c in cands if c["kind"] == "bugfix")
    print(f"{args.repo}: {len(cands)} candidates "
          f"({bugs} bug-fix, {len(cands) - bugs} hard-negative) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
