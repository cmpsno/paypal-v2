# paypal-v2 — a drift-aware online fraud model

The sequel to the PayPal hackathon classifier. The v1 build proved
the rules work and proved the offline model can't go live. This repo
is the answer to that: a model that accounts for drift, scores live
transactions, and earns its way online.

**Status: sketch only. Nothing trained, nothing pushed.**
The pipeline design is in `docs/v2-online-drift-pipeline.md`.
Phase 0 has not started.

## Why v1 can't go online — the two blockers

1. **The features don't exist at decision time.** The January model
   scores with `log1p(amount)` + v1–v28. A live Sandbox transaction
   has no v1–v28. There is nothing to score. This is not a tuning
   problem; the model literally cannot run on a live payment.
2. **The labels move.** The January model learned January's labeling
   boundary, not fraud. Inside January it is perfect (PR-AUC 1.0,
   98/98, 0 false positives, threshold 0.39). On the 432-row April
   batch it scores every row at probability ≤ 0.0001 and catches
   **0 of 13** fraud. That collapse is concept drift — and April is
   only a batch change, not months of real drift. Any model that
   trains once and ships forever will meet the same fate.

## The loop, in one paragraph

Train a model **only on features available at decision time**
(amount, velocity, instrument history, device, geo — the same
signals the rules use; never v1–v28). Score it in **shadow mode**
while the rules keep deciding. Collect the **delayed labels**
(chargebacks and confirmed fraud arrive days later). **Retrain on
a sliding window** of recent labeled data on a schedule, **watch
for drift** (feature distributions and flag rate, plus precision
on delayed labels), and **recalibrate the threshold** as the score
distribution shifts. Promote the model to live only when it beats
the rules on a **recent holdout** — champion/challenger, with a
rollback to rules-only. The rules stay the guardrail underneath;
the model earns its way online, it is never handed the decision.

## Phases

| Phase | What | Status |
|---|---|---|
| 0 | Live-feature logistic regression, evaluated **offline** — time-based holdout, PR-AUC, recall at fixed FP, threshold, SHAP | Not started — see `docs/phase-0-plan.md` |
| 1 | Shadow scoring on live traffic, drift monitors running | Not started |
| 2 | Scheduled retraining + threshold recalibration on delayed labels | Not started |
| 3 | Promote to live with rules as guardrail + rollback | Not started |

## Layout

- `backend/`, `frontend/` — inherited from the OG repo: the rules
  classifier that decides live, the dashboard, the monitoring loop.
  The v1 offline model (`backend/ml/`) stays as the evaluated
  baseline; it never scores a live transaction.
- `v2/features/` — decision-time feature definitions (live only).
- `v2/shadow/` — shadow scoring: model scores, rules decide.
- `v2/labels/` — delayed-label collection (chargebacks, review outcomes).
- `v2/retrain/` — sliding-window retraining schedule and runs.
- `v2/drift/` — drift monitors (feature PSI/KS, flag rate, delayed precision).
- `v2/promote/` — champion/challenger evaluation and promotion bar.
- `docs/` — `v2-online-drift-pipeline.md` (the sketch),
  `phase-0-plan.md` (the first step), plus the OG docs.

## Data — not committed

No dataset is committed in this repo. Datasets are downloaded
locally into `data/raw/` and gitignored (same rule as the OG repo).
See `data/README.md`. January's only live feature is `Amount`
(amount-only PR-AUC 0.59 — not a model that can beat the rules),
so Phase 0 needs a real live-feature dataset. IEEE-CIS Fraud
Detection (Kaggle) is the candidate.

## What "beats the rules" means

Not accuracy — the accuracy trap applies here too. The rules catch
all 98 January frauds while flagging 27.2% (15,491) of transactions
for review; the January ML model caught the same 98 flagging 0.17%
(98). A v2 model has to match that recall at equal-or-lower review
volume, on a **recent, time-based** holdout. Random splits are
banned: drift is the point, so the holdout must be the future.

## Related

- OG repo (v1, live): https://github.com/cmpsno/paypal
- Live service (rules decide): https://paypal-risk-api.onrender.com
- Full evaluation behind v1: `docs/ml-offline.md`, and
  `~/workspace/paypal-ml-baseline/evaluation.md` (outside this repo)

## Licence

MIT — see `LICENSE`. That covers this project's code only, not any
dataset, which carries its own licence.
