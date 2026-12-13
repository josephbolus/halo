"""SFT training entrypoint — dry-run ready NOW, training on acceptance.

Pre-acceptance there is no Glimmer endpoint and no GPU signup (hard
limits), so the valuable work is proving the training job cannot fail
for a dumb reason on day one: this module validates the QLoRA config
and every SFT row (each assistant target must pass the strict schema
parser; train/eval source functions must be disjoint; class balance and
witness coverage are reported), estimates token/step counts, and prints
the exact plan. ``--execute`` refuses until an endpoint is configured,
so nobody can accidentally launch a half-set-up run.

Usage:
    python -m halo_reviewer.train_sft --dry-run
    python -m halo_reviewer.train_sft --config configs/sft_qlora.json --dry-run
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .schema import parse_review
from .scorer import load_jsonl

REQUIRED_CONFIG_KEYS = {"base_model", "method", "lora", "training", "data"}


def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    missing = REQUIRED_CONFIG_KEYS - set(cfg)
    if missing:
        raise ValueError(f"config missing keys: {sorted(missing)}")
    if cfg["method"] != "qlora_sft":
        raise ValueError(f"unsupported method: {cfg['method']}")
    if cfg["lora"]["r"] <= 0 or cfg["training"]["epochs"] <= 0:
        raise ValueError("lora rank and epochs must be positive")
    return cfg


def validate_sft_rows(rows: list[dict], split_name: str) -> dict:
    """Every row: 2 chat messages; assistant target parses strictly."""
    statuses, sources = Counter(), set()
    chars = 0
    witness_verified = 0
    for row in rows:
        msgs = row["messages"]
        if [m["role"] for m in msgs] != ["user", "assistant"]:
            raise ValueError(f"{split_name}: bad message roles in {row['meta']['id']}")
        parse_review(msgs[1]["content"])  # raises on any malformed target
        meta = row["meta"]
        statuses[meta["status"]] += 1
        sources.add(meta["source_id"])
        chars += len(msgs[0]["content"]) + len(msgs[1]["content"])
        if meta.get("witness_verified"):
            witness_verified += 1
    return {
        "split": split_name,
        "n": len(rows),
        "statuses": dict(statuses),
        "sources": len(sources),
        "source_ids": sources,
        "approx_tokens": chars // 4,
        "witness_verified_buggy": witness_verified,
    }


def dry_run(config_path: str | Path = "configs/sft_qlora.json") -> dict:
    cfg = load_config(config_path)
    base = Path(config_path).parent.parent
    train = validate_sft_rows(load_jsonl(base / cfg["data"]["train"]), "train")
    ev = validate_sft_rows(load_jsonl(base / cfg["data"]["eval"]), "eval")
    overlap = train["source_ids"] & ev["source_ids"]
    if overlap:
        raise ValueError(f"train/eval source leak: {sorted(overlap)}")
    for s in (train, ev):
        s.pop("source_ids")
    t = cfg["training"]
    eff_batch = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    steps = -(-train["n"] // eff_batch) * t["epochs"]
    plan = {"config_ok": True, "train": train, "eval": ev,
            "effective_batch": eff_batch, "optimizer_steps": steps,
            "execute_blocked": "no Glimmer endpoint/GPU configured (pre-acceptance); dry-run only"}
    return plan


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Reviewer SFT training (dry-run pre-acceptance).")
    p.add_argument("--config", default="configs/sft_qlora.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    if a.execute:
        print("REFUSED: training execution is blocked until acceptance provides a Glimmer endpoint/GPU. Run --dry-run.")
        return 2
    plan = dry_run(a.config)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
