# Submission

<!-- One page at most. Draft prepared Dec 9, 2026; numbers land with the training run
and must match competition/submission.yaml exactly before final_review flips to true. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: none
- Team lead: @josephbolus
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Muse Glimmer 30B with Halo (LoRA SFT) to review single Python functions
for subtle, plausible-looking bugs. For every positive verdict the model must also emit a
minimal counterexample input — a witness — which our harness executes against the clean
reference implementation in a subprocess sandbox, so a catch is only counted when it is
mechanically proven, with no LLM judge in the loop. The training set (1,052 rows) pairs
real open-source functions (CPython stdlib; pyrsistent, python-slugify, sortedcontainers,
wcwidth, attrs, funcy, jmespath) and hand-written synthetic functions with witness-verified
AST-mutated buggy twins. No real bug-fix commits are trained on — those appear only in the
held-out eval sets, whose repos are disjoint from the training sources — so the reported
lift over base Glimmer is measured, not asserted.

## Result

<!-- TODO-TRAINING: headline balanced accuracy on the frozen real OOD paired eval
(base Glimmer vs The Reviewer), unit, GPU type/count, seed 17, repeats >= 3, then one
line per measured point (synthetic n=91, OOD paired n=108, regtest localization n=74),
slowdowns included. No number may appear here that submission.yaml does not hold. -->

## How to reproduce

```bash
# TODO-TRAINING: the one command from run.command in submission.yaml
```

<!-- TODO-TRAINING: GPUs needed, GPU type measured on, minutes it takes. -->

## What it builds on

- meta-models/Muse-Glimmer-30B (Apache-2.0, pinned rev 1297fd7d) — base model
- whitecircle/halo competition branch (Apache-2.0) — training stack and Glimmer recipes

## Limits

Single Python functions only; no multi-file or repo-level bugs. Only 14/37 gold bugs in
the real localization eval execute standalone in the sandbox (the rest need repo-level
pytest regression tests). Training bugs are single-operator AST mutations; real
multi-edit faults appear only in the held-out eval and are out of distribution.

## Acknowledgment

- Rules read and accepted by: <!-- TODO-FINAL: @josephbolus, YYYY-MM-DD — filled at the final_review commit -->
