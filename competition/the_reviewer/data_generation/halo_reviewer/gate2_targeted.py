"""Gate 2 targeted mining (Dec 4, it.162): fresh repos, single-line fixes.

Gate 2 growth (it.161) proved filtering the OLD pool is exhausted: the
well-posed and fuzz-verifiable filters are near-orthogonal there
(2 verified / 126 selected). This module runs the SAME well-posed-at-
selection + differential-fuzz promotion over harvest files from repos
mined for the first time (python-dotenv, orjson, itsdangerous), and
excludes source_ids already in BOTH the frozen paired OOD set and the
it.161 Gate 2 new-pairs file, so nothing is double-counted.

Frozen OOD set, frozen scorer, and frozen eval split are unchanged;
output is a separate paired file. Teacher spend $0, GPU 0.
"""
from __future__ import annotations

import json
from pathlib import Path

from halo_reviewer.build_ood import build_pairs
from halo_reviewer.fuzz_harvest import fuzz_candidate
from halo_reviewer.gate2_corpus import _train_code_hashes
from halo_reviewer.gate2_harvest import _load, select_well_posed


def targeted_pairs(harvest_paths: list[Path], exclude_paths: list[Path],
                   sft_paths: list[Path], verify: bool = True) -> tuple[list[dict], dict]:
    candidates: list[dict] = []
    for path in harvest_paths:
        candidates.extend(_load(Path(path)))
    exclude: set[str] = set()
    for path in exclude_paths:
        exclude.update(r.get("source_id") for r in _load(Path(path)))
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
              "train_overlap": 0, "harvest_files": [str(p) for p in harvest_paths]}
    return items, report


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Gate 2 targeted: fresh-repo well-posed pairs.")
    ap.add_argument("--harvest", action="append", required=True)
    ap.add_argument("--exclude", action="append",
                    default=["data/ood_paired.jsonl", "data/ood_gate2_new_localization.jsonl"])
    ap.add_argument("--sft-train", action="append", default=["data/sft_train_all.jsonl"])
    ap.add_argument("--out", default="data/ood_gate2_targeted_localization.jsonl")
    ap.add_argument("--out-report", default="data/gate2_targeted_report.json")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    items, report = targeted_pairs([Path(p) for p in args.harvest],
                                   [Path(p) for p in args.exclude],
                                   [Path(p) for p in args.sft_train],
                                   verify=not args.no_verify)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in items))
    Path(args.out_report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
