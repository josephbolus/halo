"""Gate 2 (judge, Dec 4 19:22): paired real-commit corpus, well-posed-filtered.

Gate 1 measured that only 12/54 existing OOD pairs are well-posed
single-line localization targets. Gate 2 turns that finding into a
corpus artifact with the binding harvest rule from GATE1_LINE_GROUNDING.md:

- A pair enters the LOCALIZATION eval only if classify_pair() says
  well-posed (single buggy-side diff line, gold = that line, in bounds,
  executable AST line).
- Every pair enters the DETECTION set; ill-posed buggy items carry
  `localization_eligible: False` and their ill-posed reasons, so no
  downstream consumer can mistake them for line targets.
- Leakage is fail-closed: if any Gate 2 code hash appears in the SFT
  train rows, the build raises instead of emitting a contaminated set.

Additive only: the frozen scorer, the frozen eval split, and the
existing paired OOD file are unchanged. Teacher spend: $0 — this is
the CPU-only harvest/verification half of Gate 2; teacher traces via a
non-blocked channel remain a separate, later step.
"""
from __future__ import annotations

import json
from pathlib import Path

from halo_reviewer.leakage import code_hash, extract_prompt_code
from halo_reviewer.line_grounding import classify_pair


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _pairs(items: list[dict]) -> dict[str, dict]:
    pairs: dict[str, dict] = {}
    for item in items:
        key = item.get("source_id") or item["id"]
        pairs.setdefault(key, {})[item["status"]] = item
    return {k: v for k, v in pairs.items() if "buggy" in v and "clean" in v}


def _train_code_hashes(sft_paths: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for path in sft_paths:
        if not Path(path).exists():
            continue
        for row in _load(Path(path)):
            for msg in row.get("messages", []):
                if msg.get("role") == "user":
                    code = extract_prompt_code(msg.get("content", ""))
                    if code:
                        hashes.add(code_hash(code))
    return hashes


def build_gate2(paired_path: Path, sft_paths: list[Path]) -> tuple[list[dict], list[dict], dict]:
    """Return (localization_items, detection_items, report).

    localization_items: well-posed pairs only (buggy + clean twin).
    detection_items: all pairs, buggy items annotated with
    localization_eligible + ill-posed reasons.
    Raises ValueError on any train/Gate-2 code-hash overlap.
    """
    pairs = _pairs(_load(Path(paired_path)))
    train_hashes = _train_code_hashes(sft_paths)
    localization: list[dict] = []
    detection: list[dict] = []
    reason_counts: dict[str, int] = {}
    per_repo: dict[str, dict[str, int]] = {}
    for sid in sorted(pairs):
        buggy, clean = pairs[sid]["buggy"], pairs[sid]["clean"]
        for item in (buggy, clean):
            if code_hash(item["code"]) in train_hashes:
                raise ValueError(f"leakage: Gate 2 item {item['id']} code appears in SFT train rows")
        cls = classify_pair(buggy, clean)
        repo = buggy.get("repo", "?")
        bucket = per_repo.setdefault(repo, {"pairs": 0, "well_posed": 0})
        bucket["pairs"] += 1
        annotated_buggy = dict(buggy)
        annotated_buggy["localization_eligible"] = cls["well_posed"]
        annotated_buggy["ill_posed_reasons"] = cls["reasons"]
        detection.extend([annotated_buggy, clean])
        if cls["well_posed"]:
            bucket["well_posed"] += 1
            localization.extend([buggy, clean])
        else:
            for r in cls["reasons"]:
                key = r.split(":")[0]
                reason_counts[key] = reason_counts.get(key, 0) + 1
    report = {
        "n_pairs": len(pairs),
        "n_well_posed_pairs": sum(v["well_posed"] for v in per_repo.values()),
        "n_localization_items": len(localization),
        "n_detection_items": len(detection),
        "ill_posed_reasons": reason_counts,
        "per_repo": per_repo,
        "train_overlap": 0,
    }
    return localization, detection, report


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build the Gate 2 well-posed-filtered corpus.")
    ap.add_argument("--paired", default="data/ood_paired.jsonl")
    ap.add_argument("--sft-train", action="append", default=["data/sft_train_all.jsonl"])
    ap.add_argument("--out-localization", default="data/ood_gate2_localization.jsonl")
    ap.add_argument("--out-detection", default="data/ood_gate2_detection.jsonl")
    ap.add_argument("--out-report", default="data/gate2_corpus_report.json")
    args = ap.parse_args(argv)
    loc, det, report = build_gate2(Path(args.paired), [Path(p) for p in args.sft_train])
    for path, rows in ((args.out_localization, loc), (args.out_detection, det)):
        Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(args.out_report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
