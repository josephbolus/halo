"""Dataset builder CLI.

Emits JSONL items of the shape::

    {id, code, status: "clean"|"buggy", bug_type, bug_line, explanation, source_id}

Split policy: whole source functions are assigned to train or eval
(deterministic hash of the source_id, ~25% eval) so no source function —
clean or mutated — ever appears in both splits. That keeps the eval honest:
the tuned model is scored on functions it never saw in training.

Usage:
    python -m halo_reviewer.build_dataset --out data [--max-per-operator 1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .corpus import CORPUS
from .mutations import canonicalize, equivalent_mutants, inject_bugs
from .runner import passes_all


def split_for(source_id: str, eval_fraction: float = 0.25) -> str:
    digest = int(hashlib.sha256(source_id.encode()).hexdigest(), 16)
    return "eval" if digest % 100 < int(eval_fraction * 100) else "train"


def build_items(corpus=CORPUS, max_per_operator: int = 1) -> list[dict]:
    items: list[dict] = []
    for entry in corpus:
        source_id = entry["source_id"]
        code, tests = entry["code"], entry["tests"]
        if not passes_all(code, tests):
            raise ValueError(f"corpus entry {source_id} fails its own tests")
        split = split_for(source_id)
        items.append(
            {
                "id": f"{source_id}__clean",
                "code": canonicalize(code),
                "status": "clean",
                "bug_type": None,
                "bug_line": None,
                "explanation": "Unmodified reference implementation.",
                "source_id": source_id,
                "split": split,
            }
        )
        for hn_idx, variant in enumerate(equivalent_mutants(code, tests)):
            suffix = "" if hn_idx == 0 else f"_{hn_idx + 1}"
            items.append(
                {
                    "id": f"{source_id}__hardneg{suffix}",
                    "code": variant,
                    "status": "clean",
                    "bug_type": "hard_negative",
                    "bug_line": None,
                    "explanation": "Semantics-preserving refactor (verified: passes all tests); code looks edited but is correct.",
                    "source_id": source_id,
                    "split": split,
                }
            )
        seen_types: Counter = Counter()
        for mutation in inject_bugs(code, tests, max_per_operator=max_per_operator):
            seen_types[mutation.bug_type] += 1
            suffix = "" if seen_types[mutation.bug_type] == 1 else f"_{seen_types[mutation.bug_type]}"
            items.append(
                {
                    "id": f"{source_id}__{mutation.bug_type}{suffix}",
                    "code": mutation.code,
                    "status": "buggy",
                    "bug_type": mutation.bug_type,
                    "bug_line": mutation.bug_line,
                    "explanation": mutation.explanation,
                    "source_id": source_id,
                    "split": split,
                }
            )
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build The Reviewer dataset.")
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--max-per-operator", type=int, default=1)
    args = parser.parse_args(argv)

    items = build_items(max_per_operator=args.max_per_operator)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Counter] = {}
    for split in ("train", "eval"):
        rows = [i for i in items if i["split"] == split]
        path = out_dir / f"{split}.jsonl"
        with path.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        stats[split] = Counter(i["bug_type"] for i in rows if i["status"] == "buggy")
        clean = sum(1 for i in rows if i["status"] == "clean")
        print(f"{split}: {len(rows)} items ({clean} clean, {len(rows) - clean} buggy) -> {path}")
        for bug_type, count in sorted(stats[split].items()):
            print(f"    {bug_type}: {count}")
    total_buggy = sum(sum(c.values()) for c in stats.values())
    combined = Counter()
    for c in stats.values():
        combined.update(c)
    print(f"total: {len(items)} items, {total_buggy} verified buggy")
    print("per-operator totals:", dict(sorted(combined.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
