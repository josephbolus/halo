"""Validate submission.yaml against the pack's structural contract.

Deliberately dependency-free: the manifest uses a restricted YAML subset
(2-space nested string maps, scalar values, # comments). Anything outside
that subset fails closed instead of being guessed at.
"""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED = {
    "entry": ("name", "track", "base_model"),
    "model": ("method", "config"),
    "data": ("train_file", "eval_file", "ood_file", "split_policy"),
    "eval": ("scorer", "report"),
    "reproducibility": ("seed", "readme"),
}
PATH_KEYS = {
    ("model", "config"),
    ("data", "train_file"),
    ("data", "eval_file"),
    ("data", "ood_file"),
    ("data", "regtest_loc_file"),
    ("eval", "scorer"),
    ("eval", "report"),
    ("reproducibility", "readme"),
    ("reproducibility", "colab_runbook"),
    ("reproducibility", "handoff_manifest"),
}


def _scalar(raw: str):
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        return raw[1:-1]
    if raw.isdigit():
        return int(raw)
    if raw == "":
        return ""
    if any(c in raw for c in "[]{}"):
        raise ValueError(f"unsupported scalar: {raw!r}")
    return raw


def parse_manifest(text: str) -> dict:
    root: dict = {}
    stack = [(-1, root)]
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.split("#", 1)[0].rstrip() if not line.lstrip().startswith('"') else line.rstrip()
        if not stripped.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent % 2:
            raise ValueError(f"line {lineno}: odd indent")
        key, sep, value = stripped.strip().partition(":")
        if not sep or not key:
            raise ValueError(f"line {lineno}: not a key: value line")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"line {lineno}: bad nesting")
        parent = stack[-1][1]
        value = value.strip()
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _scalar(value)
    return root


def validate_manifest(manifest: dict, repo_root: Path) -> list[str]:
    """Return a list of problems; empty means the pack is structurally sound."""
    problems: list[str] = []
    for section, keys in REQUIRED.items():
        block = manifest.get(section)
        if not isinstance(block, dict):
            problems.append(f"missing section: {section}")
            continue
        for key in keys:
            if key not in block:
                problems.append(f"missing key: {section}.{key}")
    for section, key in sorted(PATH_KEYS):
        block = manifest.get(section)
        if isinstance(block, dict) and block.get(key):
            if not (repo_root / str(block[key])).exists():
                problems.append(f"referenced path missing: {section}.{key} -> {block[key]}")
    cfg = manifest.get("model", {}).get("config")
    if cfg and (repo_root / str(cfg)).exists():
        try:
            json.loads((repo_root / str(cfg)).read_text())
        except json.JSONDecodeError as exc:
            problems.append(f"model.config is not valid JSON: {exc}")
    rows = manifest.get("data", {}).get("train_rows")
    train_file = manifest.get("data", {}).get("train_file")
    if isinstance(rows, int) and train_file and (repo_root / str(train_file)).exists():
        actual = sum(1 for _ in (repo_root / str(train_file)).open())
        if actual != rows:
            problems.append(f"data.train_rows={rows} but {train_file} has {actual} rows")
    return problems


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    manifest = parse_manifest((repo_root / "submission.yaml").read_text())
    problems = validate_manifest(manifest, repo_root)
    for problem in problems:
        print(f"INVALID: {problem}")
    print("submission.yaml OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
