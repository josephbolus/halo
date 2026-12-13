"""Gate 2 growth (Dec 4, it.161): harvest NEW well-posed localization pairs.

Gate 2 (it.160) could only relabel the existing 54 OOD pairs: 12 well-posed.
This module applies Gate 1's binding rule AT SELECTION TIME over the raw
harvest candidate pool (data/harvest_*.jsonl, 673 bug-fix candidates):

- keep only bug-fix candidates classify_pair() calls well-posed (single
  buggy-side diff line, gold = that line, in bounds, executable);
- exclude source_ids already in the frozen paired OOD set (no relabeling
  of existing eval items, no double-counting);
- leakage fail-closed: any candidate whose buggy or clean code hash
  appears in the SFT train rows raises instead of emitting;
- promote survivors ONLY through the differential-fuzz gate
  (fuzz_harvest.fuzz_candidate): a candidate enters the new localization
  set only with a sandbox-reverified diverging witness.

Output is a SEPARATE paired file (build_ood.build_pairs schema); the
frozen OOD set, frozen scorer, and frozen eval split are unchanged.
Teacher spend $0, GPU 0 — pure CPU/git-history work.
"""
from __future__ import annotations

import json
from pathlib import Path

from halo_reviewer.build_ood import build_pairs
from halo_reviewer.fuzz_harvest import fuzz_candidate
from halo_reviewer.gate2_corpus import _train_code_hashes
from halo_reviewer.leakage import code_hash
from halo_reviewer.line_grounding import classify_pair


def _load(path: Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def select_well_posed(candidates: list[dict], exclude_source_ids: set[str],
                      train_hashes: set[str]) -> tuple[list[dict], dict]:
    """Well-posed, non-excluded, leakage-clean bug-fix candidates."""
    selected: list[dict] = []
    stats = {"candidates": len(candidates), "bugfix": 0, "excluded_ood": 0,
             "not_well_posed": 0, "duplicate": 0, "selected": 0}
    seen: set[str] = set()
    for cand in candidates:
        if cand.get("kind") != "bugfix" or not cand.get("clean_code"):
            continue
        stats["bugfix"] += 1
        sid = cand.get("source_id")
        if sid in exclude_source_ids:
            stats["excluded_ood"] += 1
            continue
        if sid in seen:
            stats["duplicate"] += 1
            continue
        seen.add(sid)
        for code in (cand["code"], cand["clean_code"]):
            if code_hash(code) in train_hashes:
                raise ValueError(f"leakage: Gate 2 harvest candidate {sid} in SFT train rows")
        buggy = {"code": cand["code"], "bug_line": cand.get("bug_line"), "source_id": sid}
        clean = {"code": cand["clean_code"]}
        if not classify_pair(buggy, clean)["well_posed"]:
            stats["not_well_posed"] += 1
            continue
        selected.append(cand)
    stats["selected"] = len(selected)
    return selected, stats


def harvest_new_pairs(harvest_paths: list[Path], paired_path: Path,
                      sft_paths: list[Path], verify: bool = True) -> tuple[list[dict], dict]:
    """Return (paired_items, report) for newly verified well-posed pairs."""
    candidates: list[dict] = []
    for path in harvest_paths:
        candidates.extend(_load(Path(path)))
    exclude = {row.get("source_id") for row in _load(Path(paired_path))}
    train_hashes = _train_code_hashes([Path(p) for p in sft_paths])
    selected, stats = select_well_posed(candidates, exclude, train_hashes)
    verified: list[dict] = []
    if verify:
        seen_keys: set[tuple] = set()
        for cand in selected:
            got = fuzz_candidate(cand)
            if got is None or not got.get("verified"):
                continue
            key = (got.get("function"), got.get("witness"))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            verified.append(got)
    else:
        verified = selected
    items = build_pairs(verified)
    per_repo: dict[str, int] = {}
    for row in verified:
        per_repo[row.get("repo", "?")] = per_repo.get(row.get("repo", "?"), 0) + 1
    report = {**stats, "verified_pairs": len(verified),
              "paired_items": len(items), "per_repo_verified": per_repo,
              "train_overlap": 0}
    return items, report


def main(argv: list[str] | None = None) -> int:
    import argparse
    import glob as glob_mod

    ap = argparse.ArgumentParser(description="Gate 2: harvest new well-posed pairs.")
    ap.add_argument("--harvest-glob", default="data/harvest_*.jsonl")
    ap.add_argument("--paired", default="data/ood_paired.jsonl")
    ap.add_argument("--sft-train", action="append", default=["data/sft_train_all.jsonl"])
    ap.add_argument("--out", default="data/ood_gate2_new_localization.jsonl")
    ap.add_argument("--out-report", default="data/gate2_harvest_report.json")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    paths = [Path(p) for p in sorted(glob_mod.glob(args.harvest_glob))]
    items, report = harvest_new_pairs(paths, Path(args.paired),
                                      [Path(p) for p in args.sft_train],
                                      verify=not args.no_verify)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in items))
    Path(args.out_report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
