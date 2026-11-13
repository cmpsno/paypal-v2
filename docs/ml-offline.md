# Offline ML model — Zenodo data only

## What it is

A logistic regression trained offline on the Zenodo dataset (Fatah &
Rashid, CC BY 4.0; **January 2026 rows only: 56,962 rows, 98 fraud**).
It scores **dataset rows** — amount plus 28 PCA signals (v1–v28) — in
the dashboard's "Offline ML model" panel. The file's 432-row April
batch is excluded from training and evaluation: its v-values run
~10^6x the January scale and its amount signal is inverted (see
`~/workspace/paypal-ml-baseline/evaluation_step3.md`).

It **never scores a live PayPal transaction**. A live transaction has no
v1–v28 features, so there is nothing to feed it. The deterministic rules
engine (`backend/risk/classifier.py`) is the live decision-maker; this
model is the evaluated offline baseline that answers one research
question: do v1–v28 add predictive value beyond amount alone?

Answer: yes, on this dataset. See the numbers below.

## How it was built (Option C)

1. Training ran offline in `~/workspace/paypal-ml-baseline/`
   (`train_january_only.py`, scikit-learn 1.5.2, seed 42) — never in this
   repo, never on Render.
2. The trained weights were exported to `backend/ml/model.json`:
   scaler means/scales, 29 coefficients (log-amount + v1–v28),
   intercept, a Platt (sigmoid) calibration, and the decision
   threshold (0.39 — the midpoint of the max-F1 region on calibrated
   out-of-fold probabilities, 0.01–0.77).
3. Runtime inference is `backend/ml/inference.py` — a dot product +
   two sigmoids in the standard library. The training script verified
   it reproduces sklearn's probabilities to within 8.9e-10.
4. Sample rows are real Zenodo rows in `backend/ml/samples.json`
   (one fraud caught, one clean legitimate, one high-amount legitimate
   the model passes). Their dataset labels are shown as recorded, not
   as independently verified ground truth. All three are January rows.

## Results (January-only refit — the numbers to quote)

Method: stratified 5-fold cross-validation on January-only data,
out-of-fold probabilities, sigmoid (Platt) calibration; threshold =
midpoint of the max-F1 region, then frozen for the held-out test
(11,393 rows, 20 fraud). Full write-up:
`~/workspace/paypal-ml-baseline/evaluation.md` (January-only section)
and `metrics_january.json`. The pooled Step 1 numbers (PR-AUC 0.74,
threshold 0.99) are retired — the April batch poisoned that model's
scaler.

| Model | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Predict all legitimate | 0.002 | 0.000 | 0.000 | 0.000 |
| Amount-only logistic regression | 0.591 | 0.635 | 0.649 | 0.622 |
| **Amount + v1–v28 logistic regression** | **1.000** | **1.000** | **1.000** | **1.000** |

Held-out test (frozen threshold 0.39): amount+v PR-AUC 1.0, precision
1.0, recall 1.0 (20/20, 0 false positives).

Baselines on the same rows: amount rules catch all 98 fraud but flag
27.2% of traffic (15,491 transactions); the ML model catches all 98
while flagging 0.17% (98). Predicting everything legitimate scores
99.83% accuracy and catches zero fraud.

Read the perfect score correctly: January data is perfectly separable,
which is evidence the model reproduces the original system's labeling
boundary, not that it detects fraud in the wild. The honest claim is
"v1–v28 reproduce the labeling system's decisions on its own log" —
and the amount-only comparison is the real research result: on clean
January data, amount alone already reaches PR-AUC 0.59 (not 0.21 as
the poisoned pooled run suggested); v1–v28 take it from 0.59 to 1.0.

## API

- `GET /api/offline-model` — model card: features, threshold, metrics,
  limits.
- `GET /api/offline-samples` — the three real dataset rows.
- `POST /api/offline-score` — body `{"amount": ..., "features": {"v1": ..., ...}}`.
  All 28 PCA features are required; a missing one is a 400 error, never
  a silent zero. Returns probability, FLAG/PASS at the 0.39 threshold,
  and the top 3 contributing statistical signals (feature names only in
  the UI — PCA components, not behaviours).

## Limits — state these whenever the numbers are quoted

- Only 98 fraud rows: OOF recall is roughly 0.96–1.0, not a point.
- Labels come from the original system's decisions; missed fraud is
  plausibly recorded as not-fraud.
- This is not PayPal data and not real customer banking data.
- **Perfect separation is a warning, not a win.** PR-AUC 1.0 with
  98/98 caught and 0 false positives means the model most likely
  reproduces the original system's labeling boundary. Do not present
  it as fraud detection in the wild.
- The 0.39 threshold is the midpoint of a wide max-F1 region
  (0.01–0.77) on calibrated out-of-fold probabilities — with perfect
  separation the threshold is not a sharp optimum. (The old 0.99 was
  a calibration artifact of the pooled model; it is retired with it.)
- The suspiciously large pooled-model coefficients (v5 +17.8,
  v1 −13.3) were an artifact of the poisoned scaler. The
  January-only fit's are modest (v1 −0.16, v5 −0.14, v6 −0.07).
- The CSV does not match its README (57,394 / 111 / $33.75 median vs
  56,962 / 98 / $49.88). All numbers above are from the CSV itself —
  January rows only, April batch excluded.
