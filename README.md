# LossFunction

## Two-Tier Transaction Fraud Risk Scorer with Cost-Optimized Decisioning & Multi-Rail Indian BFSI Telemetry

[![Razorpay Buildathon](https://img.shields.io/badge/Razorpay%20Buildathon-Project%20Submission-blue.svg)](#1-project-overview--problem-statement)
[![Defense-Only Security Boundary](https://img.shields.io/badge/Security-Strictly%20Defense--Only-emerald.svg)](#2-strict-defense-only-security-boundary)
[![Tier 1 Single-Row Latency](https://img.shields.io/badge/Tier%201%20Single--Row-%3C%203ms%20(SLA%20%3C%2020ms)-blue.svg)](#3-two-tier-architecture--measured-latency)
[![Kaggle Verified](https://img.shields.io/badge/Kaggle%20Ground%20Truth-ROC--AUC%200.9850%20%7C%20PR--AUC%200.7779-gold.svg)](#7-evaluation-metrics--ground-truth-benchmarks)
[![Expected Loss Minimization](https://img.shields.io/badge/Economics-Cost--Optimal%20p*-purple.svg)](#6-dynamic-merchant-risk-profiles-cost-matrix-engine)

---

> 📖 **Deep Dive**: For additional background on the React UI, API schemas, and roadmap, see [PROJECT_DETAILS.md](./PROJECT_DETAILS.md). *(Note: `README.md` reflects the latest verified code audit, single-row latency timings, and bootstrap confidence intervals.)*

---

## 1. Project Overview & Problem Statement

Built for the **Razorpay Buildathon**, **LossFunction** is an advisory transaction fraud risk scoring and human-in-the-loop (HITL) triage prototype. It explores three practical challenges in payment gateway fraud detection:

1. **Cost Asymmetry**: Standard ML classifiers default to a static probability cutoff (e.g., $p > 0.50$), ignoring that **a false positive (blocking a legitimate customer, risking LTV churn) and a false negative (missing fraud, incurring inventory loss + chargeback fees) carry asymmetric monetary costs** that vary by merchant vertical and ticket size.
2. **Synchronous Latency Budgets**: Payment gateways enforce strict authorization latency budgets (`< 20ms`), whereas richer behavioral models and local SHAP `TreeExplainer` attributions add inference overhead and should be decoupled from the synchronous fast path.
3. **Synthetic Separability vs. Real Data**: Synthetic fraud generators with disjoint class ranges—or downsampled benchmarks relying on PCA components—can produce artificial `1.0000` ROC-AUC scores that do not reflect noisy real-world card traffic.

### Repository Scope (Two Separate Pipelines)

This repository intentionally separates **real-data evaluation** from **multi-rail Indian BFSI systems prototyping**:
- **Unaltered Kaggle Benchmark** ([`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py)): Evaluates LightGBM (Tier 1) and unweighted XGBoost (Tier 2) on the pure 284,807-row `mlg-ulb/creditcardfraud` dataset using only `Time`-derived `hour`, `Amount`, `amount_log`, and `V1`–`V28` (no synthetic features).
- **Indian BFSI Multi-Rail Prototype** ([`backend/data_pipeline.py`](./backend/data_pipeline.py), [`backend/model_pipeline.py`](./backend/model_pipeline.py), [`backend/app.py`](./backend/app.py), [`frontend/`](./frontend)): Overlays class-conditioned Indian payment signals (Cards, UPI, Net-Banking, Pincode logistics) onto a 50,000-row sample to exercise the FastAPI backend, SHAP reason-code generator, merchant persona thresholds, and React Risk Ops dashboard.

---

## 2. Strict Defense-Only Security Boundary

> ### Security & Compliance Declaration
> **LossFunction is strictly a Read-Only Advisory Scoring & Decision Support Prototype:**
> - **Zero Offensive Capabilities**: Contains **zero egress API routes** capable of autonomously triggering payment declines, account freezes, card network blocks, or merchant fund holds.
> - **Human-in-the-Loop Review Trail**: Risk recommendations (`Allow`, `Review`, `Hold`) feed an interactive review queue where human analysts retain final adjudication authority.
> - **Defense-Only Stress-Testing**: Synthetic BFSI overlays exist solely to exercise multi-rail schemas, SHAP explanations, and UI workflows.

---

## 3. Two-Tier Architecture & Measured Latency

```
                    Incoming Multi-Rail Payment Payload
                    (Card / UPI / Net-Banking / Merchant)
                                      │
                                      ▼
           ┌─────────────────────────────────────────────────────┐
           │   Tier 1: Fast Tabular LightGBM (< 20ms SLA)        │
           │   Single-row N=1: 0.08–2.84 ms (batch avg <0.001ms) │
           └──────────────────────────┬──────────────────────────┘
                                      │ Fast Score (p_t1)
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
             p_t1 < 0.20      0.20 <= p_t1 < 0.85    p_t1 >= 0.85
           ┌──────────────┐   ┌─────────────────┐   ┌──────────────┐
           │  Fast-Path   │   │   Deep Queue    │   │  Fast-Path   │
           │  Pass        │   │   (Gray Area)   │   │     Flag     │
           │ AUTO-CLEAR   │   │   ONLY these    │   │  AUTO-HOLD   │
           │ (no Tier 2)  │   │   -> Tier 2     │   │  (no Tier 2) │
           └──────┬───────┘   └────────┬────────┘   └───────┬──────┘
                  │                    │                    │
                  │                    ▼                    │
                  │   ┌───────────────────────────────────┐ │
                  │   │ Tier 2: XGBoost + CALIBRATION +   │ │
                  │   │ SHAP TreeExplainer (<500ms)       │ │
                  │   │ ONLY gray-band rows routed here   │ │
                  │   │ Platt on chronological val slice  │ │
                  │   │ + Dynamic Merchant Threshold (p*) │ │
                  │   └───────────────┬───────────────────┘ │
                  │                   │                     │
                  ▼                   ▼                     ▼
           ┌─────────────────────────────────────────────────────┐
           │   Human-in-the-Loop Risk Ops Review Dashboard       │
           │  (Analyst Overrides, Reason Codes & Unit Economics) │
           │  HITL verdicts persisted in SQLite review_decisions │
           └─────────────────────────────────────────────────────┘
```

### Latency Benchmarks (Batch-Amortized vs. True Single-Row `N=1`)

> [!NOTE]
> The training scripts (`run_kaggle_benchmark.py` and `model_pipeline.py`) compute Tier 1 latency by dividing batch prediction time over the full test set by `N` (`56,962` or `10,000` rows), which yields sub-microsecond amortized numbers (`0.0003 – 0.001 ms/row`). True single-row inference includes Python/DataFrame/C-API call overhead and is reported separately below alongside the static `45.2 ms` queue estimate saved in `data/model_metadata.json`.

| Component | Target SLA | Batch-Amortized (`time / N`) | True Single-Row (`N = 1`) | Notes |
|---|:---:|:---:|:---:|---|
| **Tier 1 (Kaggle LightGBM)** | `< 20 ms` | `0.0003 – 0.00056 ms` | **`2.835 ms`** (`predict_proba` DataFrame)<br>**`0.091 ms`** (`Booster.predict` NumPy) | 50 trees, max depth 3, features: `Amount`, `amount_log`, `hour`. |
| **Tier 1 (BFSI LightGBM)** | `< 20 ms` | `0.00095 – 0.002 ms` | **`0.077 ms`** (`Booster.predict` NumPy) | 60 trees, max depth 4, 9 fast BFSI tabular features. |
| **Tier 2 (BFSI XGBoost + SHAP)** | `< 500 ms` | — | **`6.137 ms`** (`2.577 ms` XGB + `3.560 ms` SHAP) | `45.2 ms` in `model_metadata.json` is a placeholder async queue budget. |

### Current Prototype Behavior & Production Gateway Semantics
- **Prototype Execution**: [`backend/app.py`](./backend/app.py) serves pre-scored held-out test records from `data/test_predictions.csv` and pre-computed SHAP values from `data/test_shap_values.npy`. The `/api/score_live` endpoint runs **real inference** on the serialized Tier-1 LightGBM (`data/tier1_lightgbm.txt`) + Tier-2 XGBoost (`data/tier2_xgboost.bin`) models with **Tier-1 gating** (only gray-band `0.20–0.85` rows invoke Tier 2) and applies the fitted **Tier-2 calibrator** (`data/tier2_calibrator_platt.pkl`).
- **Authorization-Time Semantics (Production Design)**: A live gateway cannot block a synchronous card authorization request on human review. In production, the `0.20–0.85` gray-area band either resolves within the auth timeout via synchronous Tier 2 scoring / 3DS step-up challenge, or authorizes at checkout while placing settlement/fulfillment on an asynchronous pre-capture hold until Tier 2 + analyst review clears.
- **Online Features & State**: Streaming features (`velocity_1h`, `card_testing_velocity_60s`, `upi_velocity_60s`) are precomputed offline in the prototype rather than queried from a live feature store (e.g., Redis/Flink); per-customer `amount_vs_historical_ratio` uses a **past-only expanding window** (`expanding().mean().shift(1)`, no lookahead). Analyst actions are persisted to a **SQLite** database (`data/review_decisions.db`, table `review_decisions`, `backend/review_store.py`) rather than an in-memory `dict`.

---

## 4. Multi-Rail Indian BFSI Telemetry (Prototype Suite)

In [`backend/data_pipeline.py`](./backend/data_pipeline.py), synthetic Indian payment signals are layered onto a 50,000-row subset of `creditcard.csv` (all 492 frauds + 49,508 sampled genuine rows):

- **Cards**: 6-digit BIN regional tiers (Metro Tier 1, National PSU, Urban Co-op, Rural Regional), `bin_regional_risk`, and 60-second card-testing retry counts (`card_testing_velocity_60s`).
- **UPI**: Virtual Payment Address (`vpa`), account age (`vpa_age_days`), and 60-second attempt velocity (`upi_velocity_60s`).
- **Net-Banking**: Bank IFSC prefix (`ifsc_code`), SHA-256 `bank_account_hash`, and continuous `netbanking_session_risk`.
- **Logistics & Behavioral Context**: Billing-vs-shipping `pincode_distance_risk`, `device_mismatch`, `ip_mismatch`, `hour_ist`, `time_mcc_anomaly` (2:00–5:00 AM IST liquid digital purchases), rolling 1-hour `velocity_1h`, `amount_vs_historical_ratio`, and smoothed `mcc_fraud_rate`.

---

## 5. Engineering Rigor: Separability, Leakage Audit & Calibration

### 1. Resolving Trivial Synthetic Separability (Initial `1.0000` AUC)
Early commits (`f2132f5`) produced `1.0000` ROC-AUC on the synthetic BFSI test split due to **trivially separable class-conditioned generator ranges** (not target leakage in the strict sense):
- Genuine `vpa_age_days` was sampled strictly in `[180, 1800)` vs. fraud in `[0, 60)`.
- Genuine `netbanking_session_risk` was sampled strictly in `[0.01, 0.15]` vs. fraud in `[0.60, 0.98]`.
- Tier 2 also included Kaggle PCA components (`V1`–`V28`) alongside synthetic signals.

Commit `120ce62` removed `V1`–`V28` from `tier2_features` in `model_pipeline.py` and added overlapping class distributions (e.g., 15% of genuine users with new VPAs, 30% of fraudsters with aged VPAs, 18% of genuine net-banking sessions with `0.35–0.60` VPN/public Wi-Fi risk, 15% genuine pincode mismatches).

### 2. Fixed Lookahead Leakage + Real Calibration; Remaining Limitations
1. **RESOLVED — Lookahead Leakage in `amount_vs_historical_ratio`**: Previously `df.groupby('customer_id')['amount_scaled'].transform('mean')` averaged each customer's amounts across the *entire* 50,000-row table (including future/test rows). [`backend/data_pipeline.py`](./backend/data_pipeline.py) now computes it **strictly causally** on a stable chronological order: `df.groupby('customer_id', sort=False)['amount_scaled'].transform(lambda s: s.expanding().mean().shift(1))`, after final time-sorting. `shift(1)` excludes the current transaction; no future/present row can leak; first transaction per customer → neutral `1.0`. Verified by recomputation. (`mcc_fraud_rate` in `model_pipeline.py` was already fit on `train_df` only.)
2. **Class-Conditioned Simulation & Base-Rate Shift** (remaining limitation): All synthetic BFSI features in `data_pipeline.py` are sampled conditional on `Class`, and retaining 100% of frauds in a 50k sample shifts fraud prevalence from `0.173%` to `1.043%` (train) / `0.750%` (test). This suite validates **pipeline integrity, not real-world accuracy**; see `run_kaggle_benchmark.py` for unaltered Kaggle ground truth.
3. **RESOLVED — Real Probability Calibration Added**: `model_pipeline.py` now fits **Platt scaling** (and isotonic regression) on a **chronological validation slice** carved from the *end of the training pool* (**not** the test set), and applies the fitted calibrator to Tier-2 probabilities. A **reliability curve** (10 bins), **Brier score** (raw vs. Platt vs. isotonic), and **ECE** are reported before/after; artifacts `data/tier2_calibrator_platt.pkl` / `data/tier2_calibrator_isotonic.pkl`, `data/calibration_report.json`, and `metrics_summary.json → calibration`. **Limitation**: with only **417 total pre-test training frauds**, the calibration slice has just **52 frauds** (and test has **75**), reliability bins in the middle/high range are sparse, Brier has sampling noise, and isotonic can overfit; **Platt** is deployed for stability. `scale_pos_weight` is retained on Tier-1/Tier-2 but its output inflation is corrected by calibration. The pure-Kaggle `run_kaggle_benchmark.py` (already chronological 60/20/20 + Platt on a validation slice) reports Brier `0.000447`→Platt, sparse middle bins around `p*`.

---

## 6. Dynamic Merchant Risk Profiles (Cost Matrix Engine)

### Mathematical Formulation

For transaction amount $A_i$ and merchant persona $k$ with gross margin $m_k$:

$$\text{Cost}_{\text{FN}}(A_i, k) = (1 - m_k \cdot \mathbb{I}_{\text{digital}}) \cdot A_i + C_{\text{chargeback\_fee}, k} + C_{\text{penalty}, k}$$
$$\text{Cost}_{\text{FP}}(A_i, k) = C_{\text{friction}, k} + C_{\text{churn}, k} + m_k \cdot A_i$$

Comparing expected loss of allowing ($\mathbb{E}[L \mid \text{Allow}] = p \cdot \text{Cost}_{\text{FN}}$) against holding ($\mathbb{E}[L \mid \text{Hold}] = p \cdot C_{\text{review}, k} + (1 - p) \cdot \text{Cost}_{\text{FP}}$):
- **With analyst review cost $C_{\text{review}, k}$** (used in [`backend/model_pipeline.py`](./backend/model_pipeline.py#L219) and [`backend/app.py`](./backend/app.py#L328-L329), clipped to `[0.01, 0.95]`):
  $$p^*(A_i, k) = \frac{\text{Cost}_{\text{FP}}(A_i, k)}{\text{Cost}_{\text{FN}}(A_i, k) + \text{Cost}_{\text{FP}}(A_i, k) - C_{\text{review}, k}}$$
- **Without review cost ($C_{\text{review}} = 0$)** (used in [`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py#L156)):
  $$p^* = \frac{\text{Cost}_{\text{FP}}}{\text{Cost}_{\text{FP}} + \text{Cost}_{\text{FN}}}$$

All cost parameters (`margin`, `C_chargeback_fee`, `C_penalty`, `C_friction`, `C_churn`, `C_review`) are domain-assumed constants configured per persona rather than fitted on test labels.

### Merchant Persona Unit Economics (`data/model_metadata.json` & `data/metrics_summary.json`)

| Persona | Ticket Size | Gross Margin ($m$) | Digital Good | Churn Loss ($C_{\text{churn}}$) | Avg $p^*$ | Economic Rationale |
|---|---|:---:|:---:|---|:---:|---|
| **Digital SaaS & Subscriptions** | ₹199 – ₹1,499 | 85% | Yes | ₹3,000 | **`69.2%`** | Zero physical inventory loss; false declines destroy recurring LTV. |
| **High-Value Electronics Retail** | ₹18,000 – ₹75,000 | 8% | No | ₹800 | **`9.2%`** | 100% physical inventory loss on thin margins; hold aggressively. |
| **Quick Commerce & Food Delivery** | ₹180 – ₹1,800 | 15% | No | ₹1,500 | **`45.9%`** | Balances perishable inventory loss against competitor switching churn. |
| **Gaming & Digital Assets** | ₹1,200 – ₹28,000 | 70% | No | ₹600 | **`38.9%`** | Instant liquid voucher cash-out risk + ₹2,400 combined dispute penalties. |

---

## 7. Evaluation Metrics & Ground-Truth Benchmarks

Both scripts use strict **chronological splits**. `model_pipeline.py` uses **60% core / 20% calibration / 20% test** (test = last 20%; calibration slice from the end of the training pool, never test). `run_kaggle_benchmark.py` uses **60/20/20**.

### Benchmark A: Unaltered Kaggle Ground Truth (`mlg-ulb/creditcardfraud`)
- **Script**: [`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py)
- **Dataset**: 284,807 real card transactions (492 frauds, 0.173% prevalence) — **Train**: 227,845 txns (417 frauds) | **Held-out Test**: 56,962 txns (75 frauds).
- **Features**: `V1`–`V28`, `Amount`, `amount_log`, `hour` (no velocity, UPI, or BFSI features).

| Metric | Point Estimate | 2,000-Sample Bootstrap 95% CI | Target |
|---|:---:|:---:|:---:|
| **PR-AUC** | **`0.7779`** | `[0.6801, 0.8562]` | `≥ 0.7000` |
| **ROC-AUC** | **`0.9850`** | `[0.9719, 0.9948]` | `≥ 0.9500` |
| **Brier Score** | **`0.000447`** | — | Unweighted log-loss |

#### Unit Economics on Kaggle (`chargeback_fee=$20`, `margin=2.5%`, `friction=$12`):
| Policy | Rule | FP | FN | Total Cost | Savings vs. Allow All |
|---|---|:---:|:---:|:---:|:---:|
| **Policy A** | Allow All | 0 | 75 | **\$9,229.26** | \$0.00 (Baseline) |
| **Policy B** | Static Cutoff ($p > 0.50$) | 7 | 22 | **\$4,176.90** | \$5,052.36 |
| **Policy C** | Dynamic Threshold ($p^*$, avg `0.231`) | 27 | 17 | **\$4,066.88** | **\$5,162.38** |

> [!IMPORTANT]
> **Statistical Uncertainty Note**: Dynamic $p^*$ catches 5 additional test frauds (`58` vs. `53` TP, with `27` vs. `7` FP), yielding **\$110.02** over static $0.50$. Across 2,000 bootstrap resamples of the 56,962 test rows (75 frauds), the 95% CI on `static_cost - optimal_cost` is **`[-$560.21, +$937.23]`** (median `+$80.34`, `P(optimal < static) = 0.580`). With only 75 test frauds, the \$110.02 difference is **not statistically distinguishable from sampling noise**.

---

### Benchmark B: Indian BFSI Stress-Testing Suite (Prototype Validation Only)
- **Scripts**: [`backend/data_pipeline.py`](./backend/data_pipeline.py) + [`backend/model_pipeline.py`](./backend/model_pipeline.py)
- **Dataset**: 50,000 rows, strictly chronological **60% core / 20% calibration / 20% test** (test = last 20%, **10,000 test / 75 frauds**; **417 pre-test training frauds**; calibration slice **52 frauds**) using class-conditioned synthetic BFSI signals. Because difficulty is determined by the generator, **this suite verifies pipeline integration and dashboard plumbing—not real-world accuracy**.

**Two-tier gated policy** (`metrics_summary.json → two_tier_gating`, `end_to_end`): Tier-1 LightGBM **gates** Tier-2 XGBoost — only **gray-band `0.20–0.85`** rows routed to XGBoost (`t1_low=0.20`, `t1_high=0.85`); Fast-Path Pass auto-clears; Fast-Path Flag auto-holds; calibrated Tier-2 vs persona `p*` on gray rows. On test: **96.1% auto-clear, 3.1% routed to Tier 2 (XGBoost compute cut ~32×), 0.8% auto-flag**.

| Metric | Measured Value (`data/metrics_summary.json`) | Notes |
|---|:---:|---|
| **Tier-2 standalone PR-AUC / ROC-AUC** (100%-routed reference) | `0.9749` / `0.9997` | Synthetic BFSI feature separability |
| **End-to-end Recall (cost-optimal p*)** | **`0.827` (62/75)** | Two-tier gated; counts Tier-1 auto-cleared frauds |
| **Frauds auto-cleared by Tier-1** | `11/75` missed | The recall cost of Tier-1 gating |
| **Frauds auto-flagged by Tier-1** | `50/75` caught | No Tier-2 needed |
| **Frauds routed to XGBoost** | `14/75`, `12` caught | `2` routed-but-missed |
| **Recall if UNGATED (100% Tier-2)** | `0.893` (67/75) | **Real tradeoff**: +recall vs. `3.1%` routing & higher cost |
| **End-to-end Precision (p*)** | `0.674` | confusion `[[9895,30],[13,62]]` |
| **Brier score (Tier-2, calibrated Platt)** | `0.000802` (raw `0.001175`) | reliability curve + ECE in `calibration_report.json` |
| **Allow All Cost** | `₹22,52,641.45` | Baseline |
| **Static ML ($p > 0.50$, gated) Cost** | `₹5,70,573.13` | confusion `[[9896,29],[13,62]]` |
| **Cost-Optimal two-tier ($p^*$, gated) Cost** | `₹4,72,535.09` | confusion `[[9895,30],[13,62]]` |
| **Savings vs. Allow All** | `+₹17,80,106.36` | two-tier gated |
| **Savings vs. Static ML** | `+₹98,038.04` | two-tier gated |
| **Cost if UNGATED 100%-Tier-2** | `₹91,063` | **lower cost but higher recall** (`0.893`); two-tier trades ~6.6pts recall for ~32× less Tier-2 compute — a real tradeoff |

---

## 8. REST API & Dashboard Capabilities

The FastAPI backend ([`backend/app.py`](./backend/app.py)) exposes 5 endpoints consumed by the React 19 + TypeScript + Vite dashboard ([`frontend/src/`](./frontend/src)):

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/transactions` | `GET` | Returns scored test transactions filtered by `persona`, `triage`, and `limit` (default `150`). |
| `/api/metrics` | `GET` | Returns `metrics_summary.json` plus live HITL `active_hitl` cost savings recalculated from the SQLite `review_decisions` table. |
| `/api/explain/{tx_id}` | `GET` | Returns local SHAP contributions, top-3 Indian BFSI reason codes, and allow-vs-hold expected loss breakdown. |
| `/api/action` | `POST` | Records analyst `Allow` / `Hold` override in **SQLite** (`data/review_decisions.db`) and returns realized INR feedback. |
| `/api/score_live` | `POST` | **Real** two-tier inference: Tier-1 LightGBM + Tier-1 gating; only gray-band rows invoke calibrated Tier-2 XGBoost; returns per-stage latency + final decision. |

---

## 9. How to Run Locally

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- Node.js 18+ and npm

### 1. Python Environment
```bash
git clone https://github.com/SakshiVerma-19/Razorpay-LossFunction.git
cd Razorpay-LossFunction

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/macOS

pip install -r requirements.txt
```

### 2. Run the Unaltered Kaggle Ground-Truth Benchmark
```bash
python backend/run_kaggle_benchmark.py
```

### 3. Generate BFSI Prototype Data, Train Models & Start API
```bash
python backend/data_pipeline.py
python backend/model_pipeline.py
uvicorn backend.app:app --reload --port 8000
```
Interactive API docs: **http://127.0.0.1:8000/docs**.

### 4. Start the Frontend Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** to inspect the Risk Ops queue, merchant personas, and SHAP waterfalls.

---

## 10. Repository Structure

```
LossFunction/
├── backend/
│   ├── app.py                  # FastAPI backend (queue, metrics, SHAP explanations, HITL actions, real two-tier /api/score_live)
│   ├── data_pipeline.py        # Indian BFSI synthetic multi-rail signal generator & stress-testing suite
│   ├── model_pipeline.py       # Tier 1 LightGBM + Tier 2 XGBoost/SHAP + persona p* evaluation
│   └── run_kaggle_benchmark.py # Pure Kaggle ground-truth benchmark (kagglehub/local CSV + p* evaluation)
├── frontend/                   # React 19 + TypeScript + Vite Dashboard
│   ├── public/                 # Logos and static SVG assets
│   ├── src/
│   │   ├── components/
│   │   │   ├── AboutModal.tsx        # Architecture overview, signal glossary & p* modal
│   │   │   ├── AnalystSidebar.tsx    # Multi-rail telemetry, SHAP waterfall, reason codes & HITL buttons
│   │   │   ├── MetricsOverview.tsx   # Realized INR savings, PR-AUC & persona benchmark table
│   │   │   ├── PersonaSelector.tsx   # Merchant persona switcher
│   │   │   └── TransactionQueue.tsx  # Filterable multi-rail queue with search & status pills
│   │   ├── App.tsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── vite.config.ts
├── data/                       # Generated datasets, models & metrics (gitignored)
├── requirements.txt            # Python dependencies (SQLite via stdlib `sqlite3`; no ORM)
├── PROJECT_DETAILS.md          # Architectural & mathematical deep dive
└── README.md                   # Verified project documentation
```
