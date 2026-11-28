# v2: Drift-aware online model — pipeline sketch

**Status: sketch only.** Design doc, not a build. No code, no training runs, no pushes.
Written 2026-11-28, from `evaluation.md`, `evaluation_step3.md`, `evaluation_step4.md`
and the live scorer in `~/workspace/paypal/backend/risk/`.

**What this is NOT:** not a rebuild of the live service. Not a claim the
current model was wrong — it did exactly what it was built to do. Not a
promise the data to build this exists yet. It doesn't, and §4 says so plainly.

---

## 1. The problem: why the current model can't go online

Two blockers, and they are different problems.

**Blocker 1 — the features don't exist at decision time.** The live model
scores with `log1p(amount)` + v1–v28. A live Sandbox transaction has no
v1–v28. There is nothing to score. This is not a tuning problem; the model
literally cannot run on a live payment. The video's "offline baseline" claim
is true for this model and stays true.

**Blocker 2 — the labels move.** The January model learned January's labeling
boundary, not fraud. Proof: it is perfect inside January (PR-AUC 1.0, 98/98,
0 false positives, threshold 0.39) and then, on the 432-row April batch, it
scores every single row at probability ≤ 0.0001 and catches **0 of 13**
fraud. Both model families collapse the same way (GBM also 0/13) — the
collapse is a property of the data shift, not the model family.

Honest caveat on that proof: April is a *different batch*, not next month.
Its v-values run ~10^5–10^6× the January scale, its fraud rate is 3.0% vs
0.17%, and the amount signal inverts (January fraud median $15,122 vs legit
~$33; April fraud median $150 vs legit $6,705). Step 3 and Step 4 both say
it plainly: April is a batch-shift result, not observed drift over time.

That caveat makes the point stronger, not weaker. If a batch change can
flip the amount signal and collapse every score to zero, then real drift
over months — fraud tactics changing, a new product, a new population —
will do the same thing to any model that trains once and ships forever.
The April 0/13 is the closest thing to a drift test this dataset has, and
the model failed it on score scale (its ranking, PR-AUC 0.776, survived;
its usable scores did not).

A drift-aware model has to solve both blockers at once: score only on
features that exist live, and keep learning as the world moves.

---

## 2. Design principles

1. **Rules stay the live decision-maker and the guardrail.** The rules
   engine (score 0–100, HOLD ≥ 50, reason codes always) decides every
   transaction until a model *earns* its way online — and stays underneath
   as the fallback afterward. Nothing in v2 replaces the rules; v2 adds a
   second opinion that has to prove itself.
2. **The model earns its way online.** Shadow first, then retraining, then
   live — each step gated by a holdout the model hasn't seen. No promotion
   on a single good month.
3. **Nothing ships on one month of data.** One month cannot show drift.
   A model trained on January and evaluated on January is a mirror, not a
   detector — the 1.0 proved that.
4. **Every claim gets a holdout.** Time-based, never random (see §7).
5. **The AI still only explains.** The explainer never decides and never
   changes the score. That boundary does not move.

---

## 3. Architecture: the loop

```mermaid
flowchart LR
    TX[Live transaction] --> RULES[Rules engine\ndecides HOLD / RELEASE]
    TX --> SHADOW[Model scores\nin shadow mode]
    RULES --> QUEUE[Review queue]
    QUEUE --> LABELS[Delayed labels\nchargebacks + analyst reviews]
    LABELS --> RETRAIN[Sliding-window retrain\non recent labeled data]
    DRIFT[Drift monitors\nPSI + flag rate + precision] --> RETRAIN
    DRIFT --> ALERT[Alert: investigate\nbefore auto-promoting]
    RETRAIN --> CHAMP[Champion / challenger]
    CHAMP -->|beats rules on RECENT holdout| LIVE[Model live\nrules as guardrail]
    CHAMP -->|fails| SHADOW
    LIVE --> ROLLBACK[Rollback to rules-only\none switch]
```

**a) Live-feature model.** Trained ONLY on features available at decision
time — the same signals the rules already use, read from the live scorer
(`backend/risk/classifier.py`, `backend/models.py`):

- `amount`, `log1p(amount)`, amount vs the account's median
  (`account_median_amount`), amount > $500
- velocity: `txns_last_60m` (3+ in 60 min is the current burst rule)
- `is_first_payee` (new payee)
- instrument status: `INSTRUMENT_DECLINED`, `TRANSACTION_REFUSED`, other
  Sandbox failure
- structuring pattern: small repeated amounts in a short window
  (current rule: 4+ prior txns ≤ $50 in 10 min)

Explicitly excluded: v1–v28. Also excluded until the feed actually
provides them: device and geo — they are *not* in the current scorer,
so the sketch does not assume they exist.

Model family: logistic regression stays the default (it won on thin data
in Step 4: amount-only LR PR-AUC 0.59 vs GBM 0.32). GBM is a comparison
model, not the ship candidate.

**b) Scoring path.** Rules decide. The model scores every transaction in
shadow — its score is logged, never acted on — until Phase 3.

**c) Delayed labels.** Fraud labels arrive days later (chargebacks,
analyst review of the queue). So the training data *always lags* the live
traffic by the label delay. The loop is built around that lag, not in
denial of it. Labels carry an arrival timestamp, so the delay itself can
be measured and modeled.

**d) Drift detection — two monitors, not one.**

- *Data drift* (inputs changing): PSI / KS tests on each feature's
  distribution, plus the score distribution. Unlabeled data is enough
  for this — it runs on live traffic whether or not labels have arrived.
- *Concept drift* (the relationship changing): precision on delayed
  labels, flag rate, and recall on the most recent labeled window. This
  is the April lesson as a monitor: the January model's scores all
  collapsed to ≤ 0.0001 on April — a score-distribution monitor would
  have caught that before any label arrived.

Thresholds for the monitors are set in Phase 1 from the shadow baseline,
not guessed here.

**e) Retraining.** Sliding window over recent *labeled* data, on a
schedule (e.g. weekly — the exact cadence is a Phase 2 decision, set from
how fast labels arrive), not once. Each retrain is a new challenger.

**f) Threshold recalibration.** The decision threshold is re-fit on each
retrain window as the score distribution shifts. The January lesson: a
threshold tuned on one month (0.39) is meaningless on the next batch.

**g) Champion / challenger promotion.** The challenger goes live only if
it beats the champion (rules, or the current live model) on a *recent*
holdout. Rollback is one switch back to rules-only, and the rollback is
tested before anything goes live — not discovered during an incident.

---

## 4. The data gap, stated honestly

**What exists:** one month of labeled data (January 2026: 56,962 rows,
98 fraud) on a schema that cannot score live, plus a 432-row April batch
that is incompatible with it and must never be pooled. That is the whole
labeled dataset.

**What the loop needs:** a stream of labeled outcomes over time, on one
consistent schema, with live-available features only. The time dimension
is the whole point — one month cannot show drift, cannot test a retrain,
cannot validate a drift monitor. There is no way to build Phase 1 without
it.

**The concrete data work required before Phase 1 can start:**

1. **Months of labeled transactions on the live-feature schema.**
   Log every scored transaction with its live features, its rules score,
   and its model shadow score — then label outcomes as they arrive
   (chargebacks, analyst review decisions). The collection has to run
   for months, not days.
2. **Labels with arrival timestamps.** Without them the label delay can't
   be measured, and the retraining window can't be defined.
3. **Review outcomes from the queue.** Which flagged transactions were
   actually fraud vs false positives — that is the precision signal the
   concept-drift monitor runs on.
4. **Score and feature distributions over time, even unlabeled.** Drift
   detection does not need labels; the distributions alone justify the
   monitors.

If that stream cannot be collected, v2 stays a Phase 0 exercise — which
is still useful (see §6), but it is not an online model.

---

## 5. Bridging the data gap with David's input

David Kerman is a JPMorganChase fraud-risk VP who reviewed this project
and called the rules engine "a much more basic solution than what a
modern vendor would use." This section is about what his input can and
cannot do for the data gap.

**The boundary, stated first: no JPMorgan confidentiality gets touched.**
David cannot hand over JPMorgan transaction data — that is not happening,
and nothing in this pipeline asks for it. No proprietary data, no internal
thresholds, no details of JPMorgan's systems. Nothing in v2 depends on
any of that. If a question would need confidential information to answer,
it is the wrong question and it is not asked.

**David's value is DIRECTION, not data.** Guidance on what to build, what
to measure, and how to think about the problem — principles and practice,
not JPMorgan internals. What he can plausibly share, in general terms:

- which features a real fraud system scores on at decision time — the
  *kind* of signals that matter, not JPMorgan's feature list;
- how fraud labels actually arrive in production and how delayed they are
  (chargeback timelines, analyst review labels) — the shape of the delay,
  not internal numbers;
- how often teams retrain in practice and what triggers a retrain;
- what drift monitoring looks like in practice — what they watch, and how
  they decide something has drifted;
- what a credible evaluation looks like to a fraud-risk VP — what would
  convince him a model's offline numbers are real.

His input shapes the pipeline. It does not substitute for the data stream.
No amount of good advice creates labeled transactions over time — §4
still has to happen.

**What data is valuable or useful, concretely** (for the collection plan
in §4, and for judging any outside dataset):

- labeled transactions over TIME on one consistent schema — the time
  dimension is the whole point;
- features available at decision time only — anything that leaks the
  future is worse than useless;
- labels WITH arrival timestamps, so the label delay itself can be modeled;
- review outcomes from the queue (which flagged transactions were actually
  fraud vs false positives);
- score and feature distributions over time even when unlabeled — drift
  detection does not need labels.

**Public / synthetic options, with the honest caveat.** The realistic
candidates for building and testing the pipeline are the IEEE-CIS Fraud
Detection dataset (Kaggle, transaction + identity tables, time-based) and
PaySim (synthetic mobile-money data with time steps). But neither matches
PayPal's schema, and the January lesson applies to them too: a model
trained on one dataset's labels may not transfer to another. They are
useful for building and testing the *pipeline* — the drift monitors, the
retraining loop, the shadow scoring — not for proving the model works on
PayPal data. A great score on IEEE-CIS would be a pipeline test, not a
fraud result.

**Questions to ask David** — direction questions, not data requests. How
to think about drift, what makes a model trustworthy, what the right
evaluation looks like, which approaches are worth pursuing:

- How should I think about drift when my labels cover one month — what
  would you watch first?
- What makes you trust a model's offline numbers, and what makes you
  distrust them?
- What does a credible retraining trigger look like in practice — a
  schedule, a drift signal, or both?
- What would you want to see on a drift dashboard before you'd believe a
  model is safe to keep online?
- Which approaches to online fraud scoring are worth pursuing for a
  project at this scale, and which are dead ends?

Nothing in this list asks for JPMorgan data, thresholds, or systems. If a
follow-up question starts needing those, it stops there.

---

## 6. Phased plan

**Phase 0 — live-feature model, evaluated offline.**
Build the LR on live features only, evaluated with the same rigor as the
January eval: PR-AUC, recall at fixed false-positive counts, threshold,
SHAP.
*Exit criteria:* the model is trained and evaluated on a time-based
holdout; its numbers are reported next to the amount-only baseline and
next to the rules at equal review volume; SHAP shows which live features
carry the decisions (and whether any single feature dominates the way
v12/v14/v17 did — if it does, that is a finding, not a win).

**Phase 1 — shadow scoring on live traffic, drift monitors running.**
The model scores live transactions in shadow; nothing is acted on. The
data-drift monitors run on the live feature distributions; the
score-distribution monitor runs on the shadow scores.
*Exit criteria:* weeks of shadow scores logged without incident; monitor
baselines established; at least one drift alert fired and investigated
(even a false alarm proves the loop works).

**Phase 2 — scheduled retraining + threshold recalibration.**
Delayed labels start arriving. Retrain on a sliding window of recent
labeled data on a schedule; re-fit the threshold each cycle; challenger
evaluated against champion on the most recent holdout.
*Exit criteria:* at least two full retrain cycles completed; the
recalibration is documented; the challenger-vs-champion comparison is
logged each cycle.

**Phase 3 — promote to live, rules as guardrail, rollback ready.**
The model goes live only when it beats the rules on a recent holdout (see
§7 for what "beats" means). Rules stay underneath; rollback to rules-only
is one switch, tested before launch.
*Exit criteria:* promotion decision written up with the holdout numbers;
rollback tested end to end; monitoring dashboard live.

---

## 7. Evaluation: what "beats the rules" means

**Not accuracy.** The accuracy trap from the video applies here too:
predicting everything legitimate scores ~99.8% accuracy and catches zero
fraud. Accuracy is never the metric.

**"Beats the rules" means one of these, on a recent time-based holdout:**
same recall at lower review volume, or higher recall at the same review
volume. The January baseline for comparison: rules catch all 98 fraud by
flagging 15,491 (27.2% of traffic); the offline ML flags 98 (0.17%) —
~158× fewer reviews. The v2 model has to reproduce that *kind* of gap
using only live features, on recent data, not on January.

**Holdout design: time-based splits, never random.** Train on the past,
test on the future — because drift is the point. Random splits leak the
future into training and hide exactly the failure this pipeline exists
to catch. The January within-month split (Jan 1–21 train → Jan 22–31
test, 29/29, 0 FP) is the template — and also the warning: perfection
on a short window means the model may be reproducing labels, not
detecting fraud.

**Metrics dashboard (tracked over time, not as one-off numbers):**

- PR-AUC over time, per retrain window
- flag rate (share of traffic held) and review volume
- precision on delayed labels (the concept-drift signal)
- PSI per feature + score-distribution drift
- threshold history (what the recalibration actually did)
- recall at fixed review volume — the number that decides promotion

Every number reported with its window. A metric without a time window is
a January number: true once, meaningless next month.

---

## 8. Risks and limits

- **Label delay means the model is always fighting the last war.**
  Labels arrive days after the transaction. A new fraud pattern runs
  uncaught until its labels arrive and the next retrain picks it up. The
  rules cover the gap — that is why they stay.
- **Feedback loops (selective labels).** The model's decisions change
  which labels you ever see: transactions you release and never review
  may be fraud you never learn about. The January data already proves
  missed fraud exists in the labels (11 rows marked fraud were labelled
  ALLOW). A model trained on reviewed-only labels inherits the review
  policy's blind spots. Mitigation: keep a small random review sample
  outside the model's influence, so the loop has ground truth it didn't
  choose.
- **Cold start.** The loop needs months of labeled data before Phase 1
  means anything. Until then, everything is Phase 0.
- **The April lesson.** A perfect score on one month means nothing about
  the next. Any 1.0 in a v2 evaluation should be treated as a warning,
  not a win.
- **The scaler lesson.** 432 extreme rows (0.75% of the data) poisoned
  the Step 1 scaler and collapsed the model for the other 99.25%.
  Retraining pipelines need per-batch validation and robust preprocessing
  — a bad batch must be caught before it trains, not after it ships.
- **Small fraud counts.** 98 fraud rows in January; recall on 13 April
  fraud has a Wilson interval of (0.00, 0.23). Every recall in this
  project is approximate. Report the intervals.

---

## 9. What stays the same

- Rules decide live until the model earns it — and stay as the guardrail
  after.
- AI explains only. It never decides, never changes the score.
- The video's story is unchanged: the rules worked, the review queue was
  the problem, the offline model was the proof that fewer reviews were
  possible. v2 is the sequel — what it would take for the model to stop
  being offline — not a correction to any of that.
- The January findings stand as the baseline everything is compared to:
  rules 15,491 flags / ML 98 flags, v12/v14/v17 carrying 99.6% of the
  offline decisions, April 0/13.

---

## Sources

All numbers from `evaluation.md`, `evaluation_step3.md`,
`evaluation_step4.md` (January-only refit, `train_january_only.py`,
`train_step3.py`, `train_step4_gbm_shap.py`) and the live scorer
(`backend/risk/classifier.py`, `backend/models.py`, `backend/risk/config.py`).
No number in this sketch comes from anywhere else. Where the source files
had no number — monitor thresholds, retrain cadence, how many weeks of
shadow scoring is enough — the sketch says the decision is made in that
phase, not here.
