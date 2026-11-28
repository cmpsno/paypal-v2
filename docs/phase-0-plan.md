# Phase 0 plan — live-feature logistic regression, evaluated offline

**Status: not started.** This is the concrete first step of the v2
pipeline. Nothing here scores a live transaction. The whole point
of Phase 0 is to find out whether a model built only on
decision-time features can beat the rules at all — before any
shadow scoring, retraining loop, or drift monitor is built.

Full design: `docs/v2-online-drift-pipeline.md`.

## The model

Logistic regression, same family as the v1 offline model
(ml-lr-2.0: PR-AUC 1.0, 98/98, 0 FP, threshold 0.39 — on
January-only data with v1–v28). Phase 0 changes one thing: the
feature set.

**Features: decision-time only.** Amount, velocity, instrument
history, device, geo — the same signals the rules use. Explicitly
excluded: v1–v28 (PCA components that don't exist on a live
transaction). If a feature can't be computed from the transaction
at the moment it arrives, it doesn't go in.

## The dataset decision (open)

The January dataset cannot carry Phase 0. Its only live-available
feature is `Amount` (plus `Time`), and amount-only logistic
regression scored PR-AUC 0.59 — not a model that can beat the
rules. The v1 model's strength came from v12/v14/v17 (99.6% of
its decisions), and those don't exist live.

**Candidate: IEEE-CIS Fraud Detection (Kaggle).** Transaction +
identity tables, time-based, with decision-time features (amount,
card, device, address, email domain, time deltas). It is the
realistic candidate for a live-feature dataset. Needs Kaggle
access. **Do not download any dataset into this repo** — keep it
in `data/raw/` locally, gitignored (see `data/README.md`).

**What would settle the decision:** the candidate dataset must
have (a) features computable at decision time, (b) enough labeled
rows across time to make a time-based holdout meaningful, and
(c) a fraud rate and feature set that don't collapse to a single
dominant signal the way January did. If IEEE-CIS fails any of
those, the fallback is PaySim (synthetic, time-stepped) to build
and test the pipeline — with the honest caveat that synthetic data
proves the pipeline, not the model.

## Evaluation protocol

- **Time-based holdout, never random.** Train on earlier data,
  test on later data. Drift is the point, so the holdout must be
  the future. Random splits would hide exactly what v2 exists
  to handle.
- **Metrics:** PR-AUC; recall at fixed false-positive rates;
  review volume at the chosen threshold (rules baseline: 98/98
  caught flagging 27.2% in January — the bar is equal recall at
  lower review volume); calibrated threshold (Platt, as in v1).
- **Explanation:** SHAP on the winning model, same as v1
  (`evaluation_step4.md` §3). If one or two features carry ~all
  the decisions again, that is label-reproduction until proven
  otherwise — flag it, don't celebrate it.
- **The April lesson, applied:** report performance on the latest
  time slice separately. A model that is perfect on the training
  window and dead on the next window is the January story
  repeating, and Phase 0 must catch it here, not in Phase 1.

## Exit criteria (all must hold)

1. A live-feature model trained and evaluated with the protocol
   above, numbers written up (same rigor as the v1 evaluation).
2. It beats the rules on the time-based holdout: equal recall at
   lower review volume, or the same volume with materially higher
   precision — not accuracy.
3. SHAP shows the decision spread across genuinely behavioral
   features, not one or two dominant signals.
4. The dataset decision is documented: which dataset, why, and
   what its limits are.

If no candidate dataset clears the bar, Phase 0's honest output
is that finding — not a model trained on Amount alone.

## What Phase 0 does NOT do

- No live scoring. No shadow mode (that's Phase 1).
- No retraining loop or drift monitor (Phases 2 and 1).
- No changes to the live service or the rules classifier.
  The OG repo's `backend/` is inherited untouched.
