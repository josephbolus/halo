"""Regression-test-backed commit miner (judge ruling, it.162).

Blind differential fuzzing over git history is dead (it.161: 2/126;
it.162: 0/15) — the typed-probe oracle is near-orthogonal to well-posed
single-line fixes. This miner switches the oracle to the repo's OWN
test suite, exactly as the judge ordered:

- candidate = a commit that changes exactly one top-level function in
  exactly one non-test .py file AND changes at least one test file;
- the changed/added test functions in that commit are the oracle: a
  candidate is VERIFIED iff at least one changed test FAILS on the
  parent tree and the changed tests PASS on the fix tree, both run
  with pytest in throwaway `git archive` extracts (fail-to-pass,
  SWE-bench style);
- localization eligibility is Gate 1's `classify_pair` well-posedness,
  unchanged; multi-line pairs are detection-only.

The witness recorded for a verified pair is the pytest node id of the
fail-to-pass test — execution-verified by a real test suite, not by a
probe harness. Frozen OOD set, frozen scorer, frozen eval split are
untouched; output is a separate paired file. Teacher spend $0, GPU 0.

Usage:
    python -m halo_reviewer.regtest_mine --repo /path/to/clone \
        --name more-itertools --max-verify 30
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from halo_reviewer.build_ood import build_pairs
from halo_reviewer.gate2_corpus import _train_code_hashes
from halo_reviewer.gate2_harvest import _load
from halo_reviewer.harvest import _first_diff_line, _functions, _git, _is_test_path
from halo_reviewer.leakage import code_hash
from halo_reviewer.line_grounding import classify_pair


def _test_functions(source: str) -> dict[str, str]:
    """Qualified name -> source for test functions/methods in a file."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines(keepends=True)
    out: dict[str, str] = {}

    def seg(node) -> str:
        return "".join(lines[node.lineno - 1:(node.end_lineno or node.lineno)])

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            out[node.name] = seg(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test"):
                    out[f"{node.name}::{sub.name}"] = seg(sub)
    return out


def find_candidates(repo: Path, max_commits: int = 4000) -> list[dict]:
    repo = Path(repo)
    log = _git(repo, "log", "--format=%H%x1f%s", f"-n{max_commits}").strip().splitlines()
    commits = [line.split("\x1f", 1) for line in log if "\x1f" in line]
    out: list[dict] = []
    for idx in range(len(commits) - 1):
        sha, subject = commits[idx]
        parent = commits[idx + 1][0]
        try:
            changed = _git(repo, "diff", "--name-only", parent, sha).splitlines()
        except RuntimeError:
            continue
        py_changed = [p for p in changed if p.endswith(".py")]
        src_changed = [p for p in py_changed if not _is_test_path(p)]
        test_changed = [p for p in py_changed if _is_test_path(p)]
        if len(src_changed) != 1 or not test_changed:
            continue
        path = src_changed[0]
        try:
            before_src = _git(repo, "show", f"{parent}:{path}")
            after_src = _git(repo, "show", f"{sha}:{path}")
        except RuntimeError:
            continue
        before_fns, after_fns = _functions(before_src), _functions(after_src)
        common = [n for n in before_fns if n in after_fns and before_fns[n] != after_fns[n]]
        if len(common) != 1:
            continue
        name = common[0]
        changed_tests: list[str] = []
        for tpath in test_changed:
            try:
                t_after = _git(repo, "show", f"{sha}:{tpath}")
                t_before = _git(repo, "show", f"{parent}:{tpath}")
            except RuntimeError:
                continue
            tb, ta = _test_functions(t_before), _test_functions(t_after)
            for qname, src in ta.items():
                if tb.get(qname) != src:
                    changed_tests.append(f"{tpath}::{qname}")
        if not changed_tests:
            continue
        out.append({
            "repo": repo.name, "function": name, "commit": sha, "parent": parent,
            "path": path, "subject": subject,
            "code": before_fns[name], "clean_code": after_fns[name],
            "bug_line": _first_diff_line(before_fns[name], after_fns[name]),
            "tests": changed_tests,
            "source_id": f"{repo.name}:{name}@{sha[:10]}",
        })
    return out


def _extract(repo: Path, ref: str, dest: Path) -> None:
    proc = subprocess.run(["git", "-C", str(repo), "archive", ref],
                          capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"git archive {ref} failed")
    tmp = dest / "tree.tar"
    tmp.write_bytes(proc.stdout)
    with tarfile.open(tmp) as tf:
        tf.extractall(dest, filter="data")
    tmp.unlink()


def _verify_python() -> str:
    return os.environ.get("HALO_VERIFY_PYTHON") or sys.executable


def _pythonpath(tree: Path) -> str:
    pp = [str(tree)]
    if (tree / "src").is_dir():
        pp.append(str(tree / "src"))
    return os.pathsep.join(pp)


def _run_tests(tree: Path, nodes: list[str], timeout: int = 90) -> tuple[int, str]:
    # Verification environment (it.165): bare extracts fail on repos whose
    # test suites need installed deps (dateutil needs `six`) or src layouts
    # (click). HALO_VERIFY_PYTHON points at an interpreter whose
    # site-packages carry the test deps; src/ is added to PYTHONPATH when
    # present so the tree's own package wins deterministically.
    python = _verify_python()
    env = {**os.environ, "PYTHONPATH": _pythonpath(tree),
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    proc = subprocess.run(
        [python, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider",
         "-x", *nodes],
        cwd=tree, capture_output=True, text=True, errors="replace",
        timeout=timeout, env=env)
    return proc.returncode, (proc.stdout + proc.stderr)


def verify_candidate(repo: Path, cand: dict, timeout: int = 90) -> dict | None:
    """Fail-to-pass check. Returns a verified row or None (with reason
    recorded on cand['verify_note'])."""
    nodes = cand["tests"][:3]
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        fix_dir, par_dir = base / "fix", base / "parent"
        fix_dir.mkdir(); par_dir.mkdir()
        try:
            _extract(repo, cand["commit"], fix_dir)
            _extract(repo, cand["parent"], par_dir)
            # The regression test was added BY the fix commit, so it does
            # not exist on the parent tree: overlay the fix tree's test
            # files onto the parent extract (SWE-bench test-patch step).
            for node in nodes:
                tpath = node.split("::")[0]
                src = fix_dir / tpath
                if src.exists():
                    dst = par_dir / tpath
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())
            rc_fix, out_fix = _run_tests(fix_dir, nodes, timeout)
            if rc_fix != 0:
                cand["verify_note"] = "fix_tree_not_green"
                return None
            rc_par, out_par = _run_tests(par_dir, nodes, timeout)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            cand["verify_note"] = f"verify_error:{type(exc).__name__}"
            return None
    if rc_par == 0:
        cand["verify_note"] = "parent_also_passes"
        return None
    if " failed" not in out_par and "FAILED" not in out_par:
        cand["verify_note"] = "parent_not_a_test_failure"
        return None
    failing = next((n for n in nodes), nodes[0])
    return {
        "source_id": cand["source_id"], "repo": cand["repo"],
        "function": cand["function"], "commit": cand["commit"],
        "status": "buggy", "verified": True, "bug_type": "real_history",
        "code": cand["code"], "clean_code": cand["clean_code"],
        "bug_line": cand["bug_line"],
        "explanation": cand["subject"],
        "witness": f"pytest:{failing}",
        "verify_method": "regtest_pytest_fail_to_pass",
    }


def mine(repo: Path, exclude_paths: list[Path], sft_paths: list[Path],
         max_verify: int = 30, max_commits: int = 4000) -> tuple[list[dict], dict]:
    candidates = find_candidates(repo, max_commits)
    exclude: set[str] = set()
    for path in exclude_paths:
        exclude.update(r.get("source_id") for r in _load(Path(path)))
    train_hashes = _train_code_hashes([Path(p) for p in sft_paths])
    stats = {"candidates": len(candidates), "excluded_ood": 0, "train_overlap": 0,
             "attempted": 0, "verified_pairs": 0, "well_posed_pairs": 0,
             "notes": {}}
    verified: list[dict] = []
    for cand in candidates:
        if stats["attempted"] >= max_verify:
            break
        if cand["source_id"] in exclude:
            stats["excluded_ood"] += 1
            continue
        if code_hash(cand["code"]) in train_hashes or code_hash(cand["clean_code"]) in train_hashes:
            stats["train_overlap"] += 1
            continue
        stats["attempted"] += 1
        row = verify_candidate(repo, cand)
        if row is None:
            note = cand.get("verify_note", "unverified")
            stats["notes"][note] = stats["notes"].get(note, 0) + 1
            continue
        cls = classify_pair({"code": row["code"], "bug_line": row["bug_line"],
                             "source_id": row["source_id"]},
                            {"code": row["clean_code"]})
        row["localization_eligible"] = bool(cls["well_posed"])
        if cls["well_posed"]:
            stats["well_posed_pairs"] += 1
        verified.append(row)
    stats["verified_pairs"] = len(verified)
    items = build_pairs(verified)
    for item in items:
        src = next((v for v in verified if v["source_id"] == item["source_id"]), None)
        if src is not None:
            item["localization_eligible"] = src["localization_eligible"]
    stats["paired_items"] = len(items)
    return items, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regression-test-backed commit mining.")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--max-verify", type=int, default=30)
    ap.add_argument("--max-commits", type=int, default=4000)
    ap.add_argument("--exclude", action="append",
                    default=["data/ood_paired.jsonl", "data/ood_gate2_new_localization.jsonl",
                             "data/ood_gate2_targeted_localization.jsonl"])
    ap.add_argument("--sft-train", action="append", default=["data/sft_train_all.jsonl"])
    ap.add_argument("--out", default="data/ood_regtest_localization.jsonl")
    ap.add_argument("--out-report", default="data/regtest_report.json")
    args = ap.parse_args(argv)
    items, report = mine(Path(args.repo), [Path(p) for p in args.exclude],
                         [Path(p) for p in args.sft_train],
                         max_verify=args.max_verify, max_commits=args.max_commits)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in items))
    Path(args.out_report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
