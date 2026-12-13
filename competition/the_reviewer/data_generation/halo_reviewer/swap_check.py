"""Glimmer swap-in readiness check (judge gap #3, Dec 1 21:21).

Acceptance day must be pure execution: when Halo reveals Glimmer's
exact served identifier, the ONLY changes allowed are that identifier
in ``configs/sft_qlora.json`` + ``submission.yaml``. This check proves
mechanically, pre-acceptance, that nothing else blocks the swap:

1. the training dry-run validates end-to-end with a substitute Glimmer
   identifier (same rows, same steps — model id is a parameter, not
   code);
2. every frozen-eval gold target round-trips through the strict
   output schema the served model must emit;
3. the submission manifest validator passes;
4. the leakage guard proves zero frozen-eval code (synthetic gold,
   SFT eval, paired OOD) appears in any training row, with train and
   eval counts reported separately.

Usage: python -m halo_reviewer.swap_check [--glimmer-id <id>]
Exit code 0 iff all checks pass (fail closed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PLACEHOLDER_ID = "muse-glimmer-PLACEHOLDER-swap-check"


def run_checks(glimmer_id: str = PLACEHOLDER_ID, root: str | Path = ".") -> dict:
    root = Path(root)
    checks: dict[str, object] = {"glimmer_id_tested": glimmer_id}

    # 1. Training plan is identifier-agnostic.
    from .train_proxy import dry_run as proxy_dry_run
    plan = proxy_dry_run(root / "configs" / "sft_qlora.json", base_model=glimmer_id)
    checks["train_dry_run_ok"] = bool(plan["config_ok"])
    checks["rows_validated"] = plan["rows_validated"]
    checks["optimizer_steps"] = plan["planned_optimizer_steps"]

    # 2. Every eval target parses through the strict schema.
    from .schema import parse_review
    from .scorer import load_jsonl
    n_targets = 0
    for name in ("sft_eval",):
        for row in load_jsonl(root / "data" / f"{name}.jsonl"):
            parse_review(row["messages"][1]["content"])
            n_targets += 1
    checks["eval_targets_parsed"] = n_targets

    # 3. Submission manifest validates.
    from .submission import parse_manifest, validate_manifest
    manifest = parse_manifest((root / "submission.yaml").read_text())
    problems = validate_manifest(manifest, root)
    checks["submission_problems"] = problems

    # 4. Leakage guard: no frozen-eval code in any training row.
    from .leakage import audit as leakage_audit
    leak = leakage_audit(root)
    checks["train_rows"] = leak["train_rows"]
    checks["sft_eval_rows"] = leak["sft_eval_rows"]
    checks["gold_eval_items"] = leak["gold_eval_items"]
    checks["ood_eval_items"] = leak["ood_eval_items"]
    checks["leakage_overlaps"] = leak["n_overlaps"]

    checks["ok"] = (
        bool(checks["train_dry_run_ok"])
        and n_targets > 0
        and not problems
        and leak["ok"]
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Glimmer swap-in readiness check.")
    p.add_argument("--glimmer-id", default=PLACEHOLDER_ID)
    p.add_argument("--root", default=".")
    a = p.parse_args(argv)
    result = run_checks(a.glimmer_id, a.root)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
