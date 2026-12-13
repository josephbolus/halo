"""Colab teacher-fetch (judge 2026-12-02 §6.3 / gap #4).

Runs INSIDE Colab, where api.meta.ai is reachable (this VM's egress
proxy refuses it), and produces rejection-sampled Muse Spark teacher
traces through the exact same verified pipeline as teacher_traces.py
(student prompt only, verdict+line+type+sandboxed-witness gate, $50
hard cap in teacher_traces.generate's accounting via the spend state).

Credential handling: the API key is read at runtime from the Colab
Secrets store (name META_MODEL_API_KEY) or, failing that, a getpass
prompt. It is never written to disk, logged, or placed in a command
line. Use a Standard-tier key only — never Contributor (it would let
Meta train on the prompts).

Locally this module is import- and mock-test only: the caller is
injectable, and --dry-run prints the selection without any network.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .scorer import load_jsonl
from .teacher_traces import MODEL, generate, select_items

API_URL = "https://api.meta.ai/v1/chat/completions"


def direct_caller(api_key: str):
    """Return a caller(system, user) -> dict posting to the Meta API."""
    def call(system: str, user: str) -> dict:
        body = json.dumps({"model": MODEL,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}],
                           "response_format": {"type": "json_object"}}).encode()
        req = urllib.request.Request(API_URL, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {api_key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:  # noqa: S310 - fixed https host
            data = json.loads(resp.read())
        return json.loads(data["choices"][0]["message"]["content"])
    return call


def get_api_key() -> str:
    try:
        from google.colab import userdata  # type: ignore
        key = userdata.get("META_MODEL_API_KEY")
        if key:
            return key
    except Exception:
        pass
    import getpass
    return getpass.getpass("Meta Model API key (Standard tier): ")


def run(data_files: list[str], out: str, n_per_class: int,
        spend_state_path: str, caller) -> dict:
    items: list[dict] = []
    for f in data_files:
        items.extend(load_jsonl(f))
    by_source = {i["source_id"]: i["code"] for i in items if i["status"] == "clean"}
    state_path = Path(spend_state_path)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"spent_usd": 0.0, "kept_total": 0}
    selected = select_items(items, n_per_class)
    rows, stats = generate(selected, caller, state, by_source)
    state["spent_usd"] += stats["spend_usd"]
    state["kept_total"] += stats["kept"]
    state_path.write_text(json.dumps(state, indent=1))
    with Path(out).open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return {**stats, "selected": len(selected),
            "cumulative_spend_usd": round(state["spent_usd"], 4)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fetch verified teacher traces from Colab (bypasses the VM egress block).")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-per-class", type=int, default=10)
    p.add_argument("--spend-state", default="data/teacher_spend.json")
    p.add_argument("--dry-run", action="store_true", help="print selection only; no network, no key")
    a = p.parse_args(argv)
    if a.dry_run:
        items: list[dict] = []
        for f in a.data:
            items.extend(load_jsonl(f))
        sel = select_items(items, a.n_per_class)
        print(json.dumps({"selected": len(sel),
                          "buggy": sum(1 for i in sel if i["status"] == "buggy")}, indent=1))
        return 0
    stats = run(a.data, a.out, a.n_per_class, a.spend_state, direct_caller(get_api_key()))
    print(json.dumps(stats, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
