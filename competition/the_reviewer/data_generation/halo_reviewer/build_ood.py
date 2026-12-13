"""Build the paired OOD eval set (judge gap #3, Dec 1 15:51).

Every execution-verified real-world buggy item gets a paired clean twin:
the post-fix version of the same function from the same commit. A model
that flags the bug but also flags its fixed twin has not localized
anything real — the pair makes false positives on genuine real-world
code measurable, which single-sided OOD sets cannot do.

Inputs are the frozen verified files (ood_fuzz_verified.jsonl,
ood_verified.jsonl); dedupe is by source_id with the fuzz-verified row
preferred (it carries a harness-reverified witness). Output items use
the standard dataset schema (id/code/status/...) plus provenance fields,
so the existing scorer consumes them unchanged.

Usage:
    python -m halo_reviewer.build_ood --out data/ood_paired.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_SOURCES = ("data/ood_fuzz_verified.jsonl", "data/ood_verified.jsonl")


def load_verified(paths) -> list[dict]:
    by_id: dict[str, dict] = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("verified") or row.get("status") != "buggy":
                continue
            if not row.get("clean_code") or row["clean_code"] == row.get("code"):
                continue
            by_id.setdefault(row["source_id"], row)
    return sorted(by_id.values(), key=lambda r: r["source_id"])


def build_pairs(verified: list[dict]) -> list[dict]:
    items: list[dict] = []
    for row in verified:
        base = {
            "repo": row.get("repo"),
            "function": row.get("function"),
            "commit": row.get("commit"),
            "source_id": row["source_id"],
            "split": "ood",
        }
        items.append({
            **base,
            "id": f"{row['source_id']}__buggy",
            "code": row["code"],
            "status": "buggy",
            "bug_type": row.get("bug_type", "real_history"),
            "bug_line": row.get("bug_line"),
            "explanation": row.get("explanation", ""),
            "witness": row.get("witness"),
            "verify_method": row.get("verify_method"),
        })
        items.append({
            **base,
            "id": f"{row['source_id']}__clean",
            "code": row["clean_code"],
            "status": "clean",
            "bug_type": None,
            "bug_line": None,
            "explanation": f"Post-fix twin of {row['source_id']}",
            "witness": None,
            "verify_method": row.get("verify_method"),
        })
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build paired OOD eval set.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", nargs="*", default=list(DEFAULT_SOURCES))
    args = parser.parse_args(argv)
    verified = load_verified(args.sources)
    items = build_pairs(verified)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    buggy = sum(1 for i in items if i["status"] == "buggy")
    print(f"{len(verified)} verified bugs -> {len(items)} paired OOD items "
          f"({buggy} buggy / {len(items) - buggy} clean twins) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
