"""Frozen-eval leakage guard (judge pass 2026-12-01 23:21, gap #5).

The training dry-run reports 1,547 validated rows = 1,456 SFT train
rows + 91 SFT eval rows. That arithmetic is only trustworthy if no
frozen-eval code can ever appear in a training row. This module proves
it mechanically and fail-closed: it hashes the exact code string the
model sees in every SFT train row (extracted from the user prompt) and
asserts zero overlap with the code hashes of

- the SFT eval rows (``data/sft_eval.jsonl``),
- the frozen synthetic gold eval (``data/eval.jsonl``), and
- the frozen paired real-bug OOD eval (``data/ood_paired.jsonl``).

Hashes are taken over the code exactly as ``schema.build_prompt``
embeds it (trailing newlines stripped), so a gold item and its prompt
form hash identically. Any overlap is reported by hash; ``ok`` is
True only when every overlap set is empty.

Usage: python -m halo_reviewer.leakage [--root .]
Exit code 0 iff no overlap (fail closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

_FENCE = re.compile(r"```python\n(.*)```", re.DOTALL)


def code_hash(code: str) -> str:
    """Hash of the code as the prompt embeds it (trailing NL stripped)."""
    return hashlib.sha256(code.rstrip("\n").encode("utf-8")).hexdigest()


def extract_prompt_code(user_content: str) -> str:
    """Pull the fenced code block out of an SFT user prompt."""
    m = _FENCE.search(user_content)
    if not m:
        raise ValueError("no fenced python block in prompt")
    return m.group(1)


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sft_code_hashes(rows: list[dict]) -> set[str]:
    return {code_hash(extract_prompt_code(r["messages"][0]["content"])) for r in rows}


def audit(root: str | Path = ".") -> dict:
    root = Path(root)
    data = root / "data"
    train_rows = _load(data / "sft_train_all.jsonl")
    sft_eval_rows = _load(data / "sft_eval.jsonl")
    gold_eval = _load(data / "eval.jsonl")
    ood = _load(data / "ood_paired.jsonl")

    train_hashes = _sft_code_hashes(train_rows)
    overlaps = {
        "train_vs_sft_eval": sorted(train_hashes & _sft_code_hashes(sft_eval_rows)),
        "train_vs_gold_eval": sorted(
            train_hashes & {code_hash(r["code"]) for r in gold_eval}
        ),
        "train_vs_ood_eval": sorted(
            train_hashes & {code_hash(r["code"]) for r in ood}
        ),
    }
    n_overlap = sum(len(v) for v in overlaps.values())
    return {
        "train_rows": len(train_rows),
        "sft_eval_rows": len(sft_eval_rows),
        "gold_eval_items": len(gold_eval),
        "ood_eval_items": len(ood),
        "train_unique_code_hashes": len(train_hashes),
        "overlaps": overlaps,
        "n_overlaps": n_overlap,
        "ok": n_overlap == 0,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Frozen-eval leakage audit.")
    p.add_argument("--root", default=".")
    a = p.parse_args(argv)
    result = audit(a.root)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
