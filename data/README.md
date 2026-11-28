# Data — not committed

No dataset is committed in this repo. Same rule as the OG repo
(`cmpsno/paypal`): datasets are downloaded locally, never pushed.

Ignored by `.gitignore` (inherited from the OG repo):

- `data/raw/` — local dataset files live here
- `*.csv` — any CSV anywhere in the repo

## The January dataset (OG evaluation)

Fatah, H.H. and Rashid, Z.N. (2026). *A Deployment-Derived Online
Banking Fraud Detection Inference-Log Dataset from a Live
Cloud-Based Deep Learning System* [Dataset]. Zenodo.
DOI: https://doi.org/10.5281/zenodo.20030064
(Zenodo record: https://zenodo.org/records/20777880).
Licence: CC BY 4.0.

January 2026: 56,962 rows, 98 fraud. The 432-row April batch is
incompatible with January — never pool them.

## What v2 needs that January doesn't have

January's only live-available feature is `Amount` (v1–v28 are PCA
components that don't exist on a live transaction). A drift-aware
online model needs labeled transactions **over time**, on one
consistent schema, with decision-time features. See
`docs/phase-0-plan.md` for the dataset decision — IEEE-CIS Fraud
Detection (Kaggle) is the current candidate. Do not download any
dataset into this repo; keep it in `data/raw/` locally.
