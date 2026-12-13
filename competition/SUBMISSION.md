# Submission

<!-- One page at most. Draft prepared Dec 9, 2026; numbers land with the training run
and must match competition/submission.yaml exactly before final_review flips to true. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal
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

Headline — frozen real OOD paired eval (n=108), balanced accuracy, 1× B200,
greedy decoding, seed 17: **base Glimmer 0.000 → The Reviewer 0.537**
(base fails the output contract on 108/108 items; the fine-tune on 0).
A seed-19 repeat on the identical harness reproduced every number
exactly (greedy decoding is deterministic here); a seed-18 repeat
matched on the synthetic set and was still running on the remaining
sets at the cutoff. Every measured point is in
`competition/submission.yaml` (`result.points`).

- Synthetic mutations (n=91): base 0.508 → tuned **0.975** balanced
  accuracy (bug recall 0.016 → 0.951; format-failure rate 0.912 → 0.000;
  verified bug recall 0.721 — 44 of 61 bugs caught with a working proof).
- Real OOD pairs (n=108): base 0.000 → tuned **0.537** (precision 1.000,
  zero false accusations; bug recall 0.074 — precise but conservative;
  verified bug recall 0.019).
- Regtest localization (n=74): tuned **0.541** balanced accuracy.

## How to reproduce

```bash
bash competition/the_reviewer/eval.sh
```

Scores the submitted checkpoint (base Glimmer + the LoRA adapter) on all
three frozen sets; `bash competition/the_reviewer/eval.sh meta-models/Muse-Glimmer-30B none`
scores the bare base model, and `SETS=ood_paired` restricts to the
headline set. Needs 1 GPU (measured on B200); a full three-set run takes
≈150 minutes of wall time on our Modal runs — the base model is the slow
side (it generates to the token cap on nearly every item), so a
headline-set rerun (`SETS=ood_paired`, ≈15 minutes for the tuned model)
is the practical check inside a 30-minute budget. Training:
`modal run competition/the_reviewer/modal_app.py::train`.

**Training disclosure:** the run was interrupted at step 100 of 197
(epoch 1.52, train loss ≈ 0.03) when the client session driving it died;
the submitted adapter is that run's step-100 checkpoint, a scheduled
save_steps artifact. The recipe in the repo is the canonical full run.

## What it builds on

- meta-models/Muse-Glimmer-30B (Apache-2.0, pinned rev 1297fd7d) — base model
- whitecircle/halo competition branch (Apache-2.0) — training stack and Glimmer recipes

## Limits

Single Python functions only; no multi-file or repo-level bugs. Only 14/37 gold bugs in
the real localization eval execute standalone in the sandbox (the rest need repo-level
pytest regression tests). Training bugs are single-operator AST mutations; real
multi-edit faults appear only in the held-out eval and are out of distribution.

## Acknowledgment

- Rules read and accepted by: @josephbolus, 2026-12-12
