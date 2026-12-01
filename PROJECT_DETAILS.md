# LossFunction — Comprehensive Technical Specification & Architectural Deep Dive

## Engineering Architecture, Cost-Optimal Decision Theory, Multi-Rail Indian BFSI Telemetry, Calibration Audit, and Latency Profiling

[![Project Context](https://img.shields.io/badge/Context-Razorpay%20Buildathon-blue.svg)](#1-executive-summary--design-philosophy)
[![Security Boundary](https://img.shields.io/badge/Security%20Boundary-Strictly%20Defense--Only-emerald.svg)](#2-security-boundary-governance--defense-only-posture)
[![Math Foundation](https://img.shields.io/badge/Decision%20Theory-Bayes%20Risk%20Minimization%20(p*)-purple.svg)](#3-formal-mathematical-formulation-cost-matrix-engine)
[![Tier 1 Single-Row](https://img.shields.io/badge/Tier%201%20Single--Row-%3C%203ms%20(SLA%20%3C%2020ms)-teal.svg)](#4-two-tier-architecture--measured-latency-profiling)
[![Kaggle Verified](https://img.shields.io/badge/Kaggle%20Ground%20Truth-ROC--AUC%200.9850%20%7C%20PR--AUC%200.7779-gold.svg)](#7-comprehensive-evaluation-benchmarks--uncertainty-analysis)

---

## 1. Executive Summary & Design Philosophy

**LossFunction** is an advisory transaction fraud risk scoring and human-in-the-loop (HITL) triage prototype built for the **Razorpay Buildathon**. It addresses three practical engineering challenges in payment gateway fraud mitigation:

1. **Cost Asymmetry**: Standard ML classifiers default to a fixed cutoff (such as $p > 0.50$), treating false positives and false negatives symmetrically. In payment processing, **a false positive (blocking a genuine customer, risking LTV churn) and a false negative (missing fraud, incurring inventory loss + chargeback fees) impose unequal financial costs** that vary widely across merchant verticals and ticket sizes.
2. **Synchronous Card Authorization Budgets**: Payment gateways enforce tight latency budgets (`< 20ms`) during synchronous card authorization, whereas heavier tree ensembles and local SHAP `TreeExplainer` attributions add latency overhead and should be decoupled from the synchronous fast path.
3. **Synthetic Separability vs. Real Data**: Synthetic fraud generators with non-overlapping feature intervals—or downsampled benchmarks relying on anonymized PCA components—can produce artificial `1.0000` ROC-AUC scores that fail to reflect noisy production card traffic.

### Repository Scope (Two Separate Pipelines)

This repository deliberately separates **real-data benchmarking** from **multi-rail Indian BFSI systems prototyping**:

- **Pipeline A — Unaltered Kaggle Ground Truth** ([`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py)): Trains and evaluates Tier 1 LightGBM and Tier 2 unweighted XGBoost on the pure 284,807-row `mlg-ulb/creditcardfraud` dataset using only `V1`–`V28`, `Amount`, `amount_log`, and `Time`-derived `hour` (zero synthetic overlays).
- **Pipeline B — Indian BFSI Multi-Rail Prototype** ([`backend/data_pipeline.py`](./backend/data_pipeline.py), [`backend/model_pipeline.py`](./backend/model_pipeline.py), [`backend/app.py`](./backend/app.py), [`frontend/`](./frontend)): Overlays class-conditioned Indian payment signals (Cards, UPI, Net-Banking, Pincode logistics) onto a 50,000-row sample to exercise the FastAPI backend, SHAP reason-code generator, persona cost matrix, and React Risk Ops dashboard.

---

## 2. Security Boundary, Governance & Defense-Only Posture

> ### Explicit Defense-Only Boundary Declaration
> **LossFunction is strictly a Read-Only Advisory Scoring & Decision Support Prototype:**
> - **Zero Offensive Capabilities**: Contains **zero egress API routes** capable of autonomously triggering payment declines, account bans, card network blocks, or merchant fund freezes.
> - **Human-in-the-Loop Review Trail**: Every risk recommendation (`Allow`, `Review`, `Hold`) feeds an interactive review queue where human analysts retain final adjudication authority.
> - **Advisory Verdict Semantics**: Model outputs ($p$, $p^*$, reason codes) represent advisory risk intelligence for operations analysts and gateway policy rule engines.
> - **Defense-Only Stress-Testing**: Synthetic BFSI data generation modules exist solely to exercise multi-rail schemas, SHAP explanations, and dashboard workflows.

---

## 3. Formal Mathematical Formulation: Cost Matrix Engine

### 3.1 Decision Theory & Bayes Risk Formulation

Let each transaction be represented by feature vector $X \in \mathbb{R}^d$ and ticket amount $A \in \mathbb{R}^+$, with true label $y \in \{0, 1\}$ ($0$ = genuine, $1$ = fraud). Given an estimated posterior fraud probability:

$$p(X) = P(y = 1 \mid X)$$

let the binary decision be $\hat{y} \in \{0, 1\}$, where $\hat{y} = 0$ is **Allow (Pass)** and $\hat{y} = 1$ is **Hold (Flag for Review)**.

### 3.2 Asymmetric Loss Matrix

For merchant vertical $k$, decision costs are defined as:

| Ground Truth ($y$) | Decision $\hat{y} = 0$ (Allow) | Decision $\hat{y} = 1$ (Hold) |
|---|---|---|
| **Genuine ($y = 0$)** | **True Negative (TN)**: $\text{Cost} = 0$ | **False Positive (FP)**: $\text{Cost}_{\text{FP}}(A, k)$ |
| **Fraud ($y = 1$)** | **False Negative (FN)**: $\text{Cost}_{\text{FN}}(A, k)$ | **True Positive (TP)**: $\text{Cost}_{\text{TP}}(k) = C_{\text{review}, k}$ |

#### 1. Cost of a False Negative ($\text{Cost}_{\text{FN}}$)
When fraud passes undetected, the merchant bears physical inventory loss (or zero marginal inventory loss for digital goods), plus gateway chargeback fees and network dispute penalties:

$$\text{Cost}_{\text{FN}}(A, k) = (1 - m_k \cdot \mathbb{I}_{\text{digital}}) \cdot A + C_{\text{chargeback\_fee}, k} + C_{\text{penalty}, k}$$

*(Note: in [`backend/model_pipeline.py`](./backend/model_pipeline.py#L216-L217) and [`backend/app.py`](./backend/app.py#L323-L324), `prod_loss = 0.0 if is_digital else amount`, corresponding to zero inventory loss for `digital_saas` and full `amount` loss for physical/liquid personas; in [`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py#L151), `c_fn = Amount + 20.0`.)*

#### 2. Cost of a False Positive ($\text{Cost}_{\text{FP}}$)
When a genuine customer is blocked, the merchant incurs immediate friction, LTV churn risk, and the lost gross margin on that transaction:

$$\text{Cost}_{\text{FP}}(A, k) = C_{\text{friction}, k} + C_{\text{churn}, k} + m_k \cdot A$$

#### 3. Cost of a True Positive ($\text{Cost}_{\text{TP}}$)
In the BFSI persona engine, holding a fraudulent transaction avoids $\text{Cost}_{\text{FN}}$ while incurring analyst review cost $C_{\text{review}, k}$. In the simplified Kaggle USD evaluation, $C_{\text{review}} = 0$.

---

### 3.3 Derivation of the Cost-Optimal Decision Threshold ($p^*$)

**Expected Loss of Allowing ($\hat{y} = 0$):**
$$\mathbb{E}[L \mid \hat{y} = 0, X] = p(X) \cdot \text{Cost}_{\text{FN}}(A, k)$$

**Expected Loss of Holding ($\hat{y} = 1$):**
$$\mathbb{E}[L \mid \hat{y} = 1, X] = p(X) \cdot C_{\text{review}, k} + (1 - p(X)) \cdot \text{Cost}_{\text{FP}}(A, k)$$

Holding minimizes expected loss when $\mathbb{E}[L \mid \hat{y} = 1, X] < \mathbb{E}[L \mid \hat{y} = 0, X]$:

$$p(X) \cdot C_{\text{review}, k} + (1 - p(X)) \cdot \text{Cost}_{\text{FP}}(A, k) < p(X) \cdot \text{Cost}_{\text{FN}}(A, k)$$

$$\text{Cost}_{\text{FP}}(A, k) < p(X) \cdot \left[ \text{Cost}_{\text{FN}}(A, k) + \text{Cost}_{\text{FP}}(A, k) - C_{\text{review}, k} \right]$$

This produces the two exact forms implemented in the repository:
1. **With analyst review cost ($C_{\text{review}, k} > 0$)** in [`backend/model_pipeline.py`](./backend/model_pipeline.py#L219) and [`backend/app.py`](./backend/app.py#L328-L329) (clipped to `[0.01, 0.95]`):
   $$p^*(A, k) = \frac{\text{Cost}_{\text{FP}}(A, k)}{\text{Cost}_{\text{FN}}(A, k) + \text{Cost}_{\text{FP}}(A, k) - C_{\text{review}, k}}$$
2. **Without review cost ($C_{\text{review}} = 0$)** in [`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py#L156):
   $$p^* = \frac{\text{Cost}_{\text{FP}}}{\text{Cost}_{\text{FP}} + \text{Cost}_{\text{FN}}}$$

All cost inputs (`margin`, `C_chargeback_fee`, `C_penalty`, `C_friction`, `C_churn`, `C_review`, plus Kaggle's `$20` chargeback / `2.5%` margin / `$12` friction) are **domain-assumed constants**; $p^*$ is computed analytically per row and is **not** fitted on test labels.

### 3.4 Operational Advisory Routing Rules ([`backend/app.py`](./backend/app.py#L136-L141))

$$\text{Advisory Recommendation} = \begin{cases} \mathbf{Hold}, & \text{if } p(X) > p^*(A, k) \\ \mathbf{Review}, & \text{if } 0.5 \cdot p^*(A, k) < p(X) \le p^*(A, k) \\ \mathbf{Allow}, & \text{if } p(X) \le 0.5 \cdot p^*(A, k) \end{cases}$$

### 3.5 Merchant Persona Parameter Profiles (`data/model_metadata.json` & `data/metrics_summary.json`)

| Parameter | Digital SaaS & Subscriptions | High-Value Electronics Retail | Quick Commerce & Food Delivery | Gaming & Digital Assets |
|---|---|---|---|---|
| **Representative Merchants** | Notion / Zoho SaaS | Croma / Apple Store | Zepto / Swiggy Instamart | Steam / WinZO Gaming |
| **MCC** | `5734` | `5732` | `5812` | `7995` |
| **Simulated Ticket Range** | ₹199 – ₹1,499 | ₹18,000 – ₹75,000 | ₹180 – ₹1,800 | ₹1,200 – ₹28,000 |
| **Gross Margin ($m_k$)** | **85%** (`0.85`) | **8%** (`0.08`) | **15%** (`0.15`) | **70%** (`0.70`) |
| **Digital Flag (`is_digital`)** | `true` | `false` | `false` | `false` |
| **Chargeback Fee ($C_{\text{chargeback}}$)** | ₹1,500 | ₹1,500 | ₹1,000 | ₹1,800 |
| **Penalty ($C_{\text{penalty}}$)** | ₹300 | ₹500 | ₹200 | ₹600 |
| **Friction Cost ($C_{\text{friction}}$)** | ₹250 | ₹300 | ₹150 | ₹200 |
| **Churn Loss ($C_{\text{churn}}$)** | **₹3,000** | ₹800 | **₹1,500** | ₹600 |
| **Review Cost ($C_{\text{review}}$)** | ₹40 | ₹80 | ₹30 | ₹50 |
| **Observed Avg $p^*$** | **`69.24%`** | **`9.21%`** | **`45.89%`** | **`38.92%`** |

---

## 4. Two-Tier Architecture & Measured Latency Profiling

### 4.1 Conceptual Gateway Flow vs. Current Prototype Execution

```mermaid
sequenceDiagram
    autonumber
    participant Gateway as Payment Gateway
    participant T1 as Tier 1 LightGBM (<20ms SLA)
    participant Triage as Triage Router
    participant T2 as Tier 2 XGBoost + SHAP
    participant HITL as Risk Ops Analyst Dashboard

    Gateway->>T1: Ingest Transaction Payload
    T1->>Triage: Emit Tier 1 Score (p_t1)
    
    alt p_t1 < 0.20 (Fast-Path Pass)
        Triage-->>Gateway: Auto-Clear at Authorization
    else p_t1 >= 0.85 (Fast-Path Flag)
        Triage-->>Gateway: Priority Hold / 3DS Challenge
        Triage->>T2: Enrich with SHAP Reason Codes
    else 0.20 <= p_t1 < 0.85 (Deep Queue Gray Area)
        Triage->>T2: Run Deep Scoring (~6.1 ms) / Pre-Capture Hold
        T2->>HITL: Stream SHAP Waterfall + Dynamic p*
        HITL-->>Gateway: Analyst Submits Allow / Hold Adjudication
    end
```

**Important Implementation Distinctions in the Current Codebase:**
1. **True Two-Tier Gating**: `model_pipeline.py` (and `run_kaggle_benchmark.py`) train Tier 1 LightGBM and Tier 2 XGBoost and then apply **Tier-1 gating**: only **gray-band** rows (`0.20 <= p_t1 < 0.85`) are routed to Tier-2 XGBoost; Fast-Path Pass auto-clears; Fast-Path Flag auto-holds. **XGBoost inference runs only on gray rows**, and **end-to-end recall** counts frauds Tier-1 auto-clears as missed. An additional 100%-routed UNGATED run is computed *only* for offline recall/cost tradeoff comparison. See `metrics_summary.json → two_tier_gating`, `end_to_end`. **Calibration**: Tier-2 probabilities get **Platt scaling** (+ isotonic reference) fitted on a **chronological validation slice**, not test; reliability curve + Brier + ECE in `data/calibration_report.json`.
2. **Prototype API Serving**: [`backend/app.py`](./backend/app.py) serves pre-scored rows from `data/test_predictions.csv` and precomputed SHAP values from `data/test_shap_values.npy`. `/api/score_live` performs **real inference** on `data/tier1_lightgbm.txt` (Tier-1), applies **Tier-1 gating**, and runs `data/tier2_xgboost.bin` + calibrator **only for gray-band** rows.
3. **Authorization-Time Semantics for `0.20–0.85`**: In a live payment gateway, a synchronous checkout request cannot wait on human analyst review. In production, gray-area traffic must either resolve within the auth window via synchronous Tier 2 scoring / 3DS step-up challenge, or soft-authorize at checkout with an asynchronous **pre-capture / settlement hold** (viable for physical goods or delayed merchant payouts, not instant digital fulfillment).

---

### 4.2 Measured Latency Benchmarks (Batch-Amortized vs. Single-Row `N=1`)

The training scripts originally logged `((time.time() - t_start) / len(X_test)) * 1000`, dividing full-batch inference time by `N` (`56,962` on Kaggle, `10,000` on BFSI), which yielded sub-microsecond amortized values (`0.0003 ms` / `0.002 ms`, rounding to `0.0` in `data/metrics_summary.json`). Additionally, `"tier2_queue_ms": 45.2` in `model_pipeline.py` is a hardcoded estimate.

Direct `N = 1` single-row measurements on this machine establish the actual Python call overhead:

| Model / Path | Batch-Amortized (`time / N`) | True Single-Row (`N = 1`) | Target SLA |
|---|:---:|:---:|:---:|
| **Kaggle Tier 1 LightGBM** (50 trees, depth 3, 3 features) | `0.0003 – 0.00056 ms` | **`2.835 ms`** (`LGBMClassifier.predict_proba`, 1-row DataFrame)<br>**`0.091 ms`** (`Booster.predict`, 1-row NumPy) | `< 20 ms` |
| **BFSI Tier 1 LightGBM** (60 trees, depth 4, 9 features) | `0.00095 – 0.002 ms` | **`0.077 ms`** (`Booster.predict`, 1-row NumPy) | `< 20 ms` |
| **BFSI Tier 2 XGBoost + SHAP** (100 trees, depth 5, 15 features) | — | **`6.137 ms`** (`2.577 ms` XGB + `3.560 ms` SHAP `TreeExplainer`) | `< 500 ms` |

---

## 5. Multi-Rail Indian BFSI Telemetry & Feature Engineering

All 15 BFSI features exist exclusively in [`backend/data_pipeline.py`](./backend/data_pipeline.py) and [`backend/model_pipeline.py`](./backend/model_pipeline.py) (they are **not** present in `data/creditcard.csv` or `run_kaggle_benchmark.py`):

| Feature Name | Tier | Rail | Type | Implementation Details |
|---|:---:|:---:|:---:|---|
| `amount_scaled` | T1, T2 | All | Float | Amount scaled into merchant persona price bands (₹180 – ₹75,000+). |
| `hour_ist` | T1, T2 | All | Int | Derived from `(Time / 3600) % 24`, with night overrides (`2–4 AM`) on `8%` of genuine and `35%` of fraud rows. |
| `time_mcc_anomaly` | T1, T2 | All | Binary | `1` when `2 <= hour_ist <= 5` and persona is `gaming_assets` or `digital_saas` (or `35%` of fraud rows). |
| `velocity_1h` | T1, T2 | All | Int | Rolling 3,600s count per `customer_id` (`closed='left'`), plus `+1` or `+2` synthetic boost on `60%` of fraud rows. |
| `card_testing_velocity_60s` | T1, T2 | Card | Int | Sampled `[0–2]` for genuine (`p=[0.88, 0.10, 0.02]`) vs. `[0–5]` for fraud. |
| `bin_regional_risk` | T1, T2 | Card | Float | Mapped from 7 sample Indian BINs (`0.015` HDFC Metro up to `0.085` Aryavart Gramin Regional). |
| `payment_method_risk` | T1, T2 | All | Float | Card: `bin_regional_risk`; UPI: `min(upi_velocity_60s * 0.12, 0.60) + max(0, 1 - vpa_age_days/365) * 0.35`; Net-Banking: `netbanking_session_risk`. |
| `upi_velocity_60s` | T1, T2 | UPI | Int | Sampled `[0–2]` for genuine UPI (`p=[0.85, 0.12, 0.03]`) vs. `[0–4]` for fraud UPI. |
| `mcc_fraud_rate` | T1, T2 | Merchant | Float | Empirical Bayes smoothed target encoding fit on `train_df` only (`smoothing=10`, `global_prior=0.010425`). |
| `amount_vs_historical_ratio` | T2 | Behavioral | Float | `amount_scaled / past_mean`, past-only per-customer **expanding** mean `expanding().mean().shift(1)` on stable chronological order (excludes current; no future/present leakage; first tx → `1.0`); see Section 6.2. |
| `pincode_distance_risk` | T2 | Logistics | Float | Baseline `0.05`; `15%` genuine mismatch (`0.15–0.45`), `65%` fraud remote mismatch (`0.65–0.90`), `35%` fraud local (`0.10–0.40`). |
| `device_mismatch` | T2 | Device | Binary | `12%` genuine vs. `75%` fraud. |
| `ip_mismatch` | T2 | Network | Binary | `14%` genuine vs. `70%` fraud. |
| `vpa_age_days` | T2 | UPI | Int | Genuine: `85%` in `[90, 1200)`, `15%` in `[5, 90)`; Fraud: `70%` in `[1, 60)`, `30%` in `[90, 450)`. |
| `netbanking_session_risk` | T2 | Net-Banking | Float | Genuine: `82%` in `[0.05, 0.35]`, `18%` in `[0.35, 0.60]`; Fraud: `78%` in `[0.50, 0.88]`, `22%` in `[0.20, 0.45]`. |

---

## 6. Synthetic Separability Post-Mortem, Leakage Audit & Calibration

### 6.1 Trivial Separability vs. Target Leakage
Early commit `f2132f5` scored **ROC-AUC `1.0000`** and **PR-AUC `0.9996`** on the BFSI test split. That `1.0000` AUC came from **trivially separable synthetic distributions** (disjoint `vpa_age_days` `[180, 1800)` vs. `[0, 60)`, disjoint `netbanking_session_risk` `[0.01, 0.15]` vs. `[0.60, 0.98]`) combined with Kaggle `V1`–`V28` PCA features on a 50k subset—not target leakage in the strict sense.

Commit `120ce62` removed `V1`–`V28` from `tier2_features` in `model_pipeline.py` and introduced overlapping distributions in `data_pipeline.py`.

### 6.2 Remaining Code Audit Findings

1. **RESOLVED — Lookahead Leakage in `amount_vs_historical_ratio`**: Previously `cust_avg_amounts = df.groupby('customer_id')['amount_scaled'].transform('mean')` aggregated across **all 50,000 rows** (including future/test-set rows) before the time split. [`backend/data_pipeline.py`](./backend/data_pipeline.py) now computes it **strictly causally**: stable chronological order + `df.groupby('customer_id', sort=False)['amount_scaled'].transform(lambda s: s.expanding().mean().shift(1))`, after final time-sorting. `shift(1)` excludes the current row; no future/present leakage; first-per-customer → `1.0`. Verified by recomputation. (Real lookahead leakage found & fixed — not merely trivially separable synthetic data.)
2. **Class-Conditioned Simulation & Base-Rate Shift** (remaining limitation): Retaining all 492 frauds in a 50,000-row sample shifts fraud prevalence from `0.173%` (`creditcard.csv`) to `1.043%` (`417 / 40,000` train-pool) and `0.750%` (`75 / 10,000` test), and synthetic features are sampled conditional on `Class`.
3. **RESOLVED — Real Probability Calibration Added**: `model_pipeline.py` now applies **Platt scaling** (+ **isotonic** reference) fitted on a **chronological validation slice** carved from the end of the training pool (**not test**), applied to Tier-2 probabilities; **reliability curve**, **Brier score**, and **ECE** before/after; artifacts `tier2_calibrator_platt.pkl`/`tier2_calibrator_isotonic.pkl`, `data/calibration_report.json`. `scale_pos_weight = pos_weight * 0.25` is retained on Tier-1/Tier-2 but its upward inflation is corrected by calibration. **Limitation**: only **417 total pre-test training frauds**; calibration slice has **52 frauds**; test has **75**; sparse middle/high reliability bins; Brier sampling noise; isotonic can overfit (Platt deployed); synthetic-prevalence calibration not guaranteed under real base-rate shift. BFSI raw→Platt Brier `0.001175`→`0.000802`. Reference tables below are **pre-calibration** (original commit `120ce62`); see `data/calibration_report.json` for current calibrated values.

| Predicted Probability Bin | Kaggle `t2_model` (`n`, `pos`, `mean_p` vs. `emp_rate`) | BFSI `tier2_xgboost.bin` (`n`, `pos`, `mean_p` vs. `emp_rate`) |
|---|---|---|
| `[0.0, 0.1)` | `n=56,871`, `pos=17`, `0.0003` vs. `0.0003` | `n=9,844`, `pos=0`, `0.0015` vs. `0.0000` |
| `[0.1, 0.2)` | `n=10`, `pos=1`, `0.1351` vs. `0.1000` | `n=40`, `pos=1`, **`0.1482` vs. `0.0250` (6× over)** |
| `[0.2, 0.3)` | `n=10`, `pos=0`, `0.2329` vs. `0.0000` | `n=12`, `pos=1`, **`0.2443` vs. `0.0833` (3× over)** |
| `[0.3, 0.4)` | `n=3`, `pos=0`, `0.3418` vs. `0.0000` | `n=7`, `pos=0`, `0.3495` vs. `0.0000` |
| `[0.4, 0.5)` | `n=8`, `pos=4`, `0.4602` vs. `0.5000` | `n=9`, `pos=1`, **`0.4556` vs. `0.1111` (4× over)** |
| `[0.5, 0.6)` | `n=2`, `pos=0`, `0.5513` vs. `0.0000` | `n=4`, `pos=1`, `0.5436` vs. `0.2500` |
| `[0.6, 0.7)` | `n=3`, `pos=2`, `0.6481` vs. `0.6667` | `n=8`, `pos=1`, **`0.6274` vs. `0.1250` (5× over)** |
| `[0.7, 0.8)` | `n=3`, `pos=1`, `0.7717` vs. `0.3333` | `n=3`, `pos=1`, `0.7367` vs. `0.3333` |
| `[0.8, 0.9)` | `n=10`, `pos=10`, `0.8557` vs. `1.0000` | `n=4`, `pos=1`, **`0.8622` vs. `0.2500` (3.4× over)** |
| `[0.9, 1.0]` | `n=42`, `pos=40`, `0.9673` vs. `0.9524` | `n=69`, `pos=68`, `0.9876` vs. `0.9855` |

---

## 7. Comprehensive Evaluation Benchmarks & Uncertainty Analysis

### 7.1 Benchmark A: Unaltered Kaggle Ground Truth (`mlg-ulb/creditcardfraud`)

Evaluated via [`backend/run_kaggle_benchmark.py`](./backend/run_kaggle_benchmark.py) on 284,807 transactions (`227,845` train / `56,962` test, `417` train frauds / `75` test frauds):

| Metric | Point Estimate | 2,000-Sample Bootstrap 95% CI | Target |
|---|:---:|:---:|:---:|
| **PR-AUC** | **`0.7779`** | `[0.6801, 0.8562]` | `≥ 0.7000` |
| **ROC-AUC** | **`0.9850`** | `[0.9719, 0.9948]` | `≥ 0.9500` |
| **Brier Score** | **`0.000447`** | — | Unweighted log-loss |

#### Unit Economics Comparison (`chargeback_fee=$20`, `margin=2.5%`, `friction=$12`, avg $p^* = 0.231$):

| Policy | Rule | FP | FN | Total Cost | Savings vs. Allow All |
|---|---|:---:|:---:|:---:|:---:|
| **Policy A** | Allow All | 0 | 75 | **\$9,229.26** | \$0.00 (Baseline) |
| **Policy B** | Static Cutoff ($p > 0.50$) | 7 | 22 | **\$4,176.90** | \$5,052.36 |
| **Policy C** | Cost-Optimal ($p^*$) | 27 | 17 | **\$4,066.88** | **\$5,162.38** |

- **Bootstrap Test on the \$110.02 Lift (`static_cost - optimal_cost`)**: Across 2,000 bootstrap resamples of the 56,962 test rows (75 frauds), the 95% CI is **`[-$560.21, +$937.23]`**, median `+$80.34`, and `P(optimal < static) = 0.580`. At `n_fraud = 75`, catching 5 extra frauds (`58` vs. `53` TP, `27` vs. `7` FP) is **within sampling noise**.
- **Cost Sensitivity Sweep on Kaggle (`static_cost - optimal_cost`)**:

| Chargeback Fee | Friction `$5` | Friction `$12` | Friction `$25` |
|---|:---:|:---:|:---:|
| **`$10`** | `+$149.85` (avg $p^* = 0.171$) | `+$109.37` (avg $p^* = 0.302$) | `+$40.77` (avg $p^* = 0.441$) |
| **`$20`** | `+$138.17` (avg $p^* = 0.121$) | **`+$110.02`** (avg $p^* = 0.231$) | `+$31.47` (avg $p^* = 0.365$) |
| **`$50`** | `+$305.37` (avg $p^* = 0.069$) | `+$139.47` (avg $p^* = 0.141$) | `+$76.97` (avg $p^* = 0.245$) |

---

### 7.2 Benchmark B: Indian BFSI Stress-Testing Suite (`data/metrics_summary.json`)

Evaluated via [`backend/model_pipeline.py`](./backend/model_pipeline.py) on 50,000 transactions, strictly chronological **60% core / 20% calibration / 20% test** (`test`=last 20%, `10,000` test / `75` frauds; `417` pre-test training frauds; calibration slice `52` frauds). Because class-conditional distributions are chosen in `data_pipeline.py`, this suite validates **pipeline plumbing and persona arithmetic**, not real-world generalization.

**Two-tier gated** policy (Tier-1 `0.20/0.85`; only gray routed to calibrated XGBoost):
- **Tier-2 standalone PR-AUC / ROC-AUC** (100%-routed reference): `0.9749` / `0.9997`
- **Tier-1 routing on test**: `9614` auto-clear (`96.1%`), `309` gray→XGBoost (`3.1%`, ~32× compute cut), `77` auto-flag; frauds `50` auto-flagged + `14` routed + `11` auto-cleared (=`75`)
- **End-to-end Recall**: `0.827` (`62/75`, p*) / `0.827` (static); **ungated 100%-Tier-2 `0.893` (`67/75`)**; precision `0.674`
- **Calibration**: raw Brier `0.001175` → **Platt `0.000802`**; isotonic `0.000857`; ECE `0.002835`→`0.000738`; reliability `data/calibration_report.json`
- **Confusion Matrices** (`[[TN, FP], [FN, TP]]`): Static (gated) `[[9896, 29], [13, 62]]`; Cost-Optimal (gated) `[[9895, 30], [13, 62]]`; Ungated Tier-2 `[[9921, 4], [8, 67]]`

| Merchant Persona | Allow All | Static ML (gated) | Cost-Optimal two-tier (p*) | Ungated Tier-2 (p*) | Savings vs. Allow All | Savings vs. Static | Avg $p^*$ | Frauds auto-cleared |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **Digital SaaS** | ₹36,000 | ₹27,223 | ₹28,983 | ₹9,600 | +₹7,017 | -₹1,760 | `69.0%` | `5` |
| **Electronics** | ₹16,05,323 | ₹4,34,263 | ₹3,31,041 | ₹43,882 | +₹12,74,282 | +₹1,03,223 | `9.1%` | `4` |
| **Quick Commerce** | ₹36,769 | ₹10,714 | ₹10,714 | ₹3,613 | +₹26,056 | `0` | `45.9%` | `2` |
| **Gaming Assets** | ₹5,74,550 | ₹98,373 | ₹1,01,798 | ₹33,968 | +₹4,72,752 | -₹3,425 | `38.9%` | `0` |
| **Portfolio Aggregate** | **₹22,52,641** | **₹5,70,573** | **₹4,72,535** | **₹91,063** | **+₹17,80,106** | **+₹98,038** | — | `11` |

---

## 8. Interactive Human-in-the-Loop Risk Ops Dashboard

Built with **React 19**, **TypeScript**, and **Vite** in [`frontend/src/`](./frontend/src):

- [`App.tsx`](./frontend/src/App.tsx): State orchestrator fetching `/api/transactions` and `/api/metrics`, handling persona switching and collapsible panels.
- [`PersonaSelector.tsx`](./frontend/src/components/PersonaSelector.tsx): Switches between `all`, `digital_saas`, `electronics`, `quick_commerce`, and `gaming_assets`.
- [`MetricsOverview.tsx`](./frontend/src/components/MetricsOverview.tsx): Displays live `REALIZED SAVINGS` / `active_hitl` audit counts and the expandable Persona Unit Economics table (`metrics_summary.json`). *(Note: the first three summary cards—`12,847`, `342`, and `11,203`—are static demo display counters in the component.)*
- [`TransactionQueue.tsx`](./frontend/src/components/TransactionQueue.tsx): Filterable queue (Action, Review Status, text search across TXN ID, Customer ID, Bank, Merchant, VPA, and IFSC) with Card/UPI/Net-Banking badges.
- [`AnalystSidebar.tsx`](./frontend/src/components/AnalystSidebar.tsx): Displays Tier 1 score/triage, SHAP waterfall feature attributions, top-3 Indian BFSI reason codes, allow-vs-hold expected loss card, and `Allow` / `Hold` HITL buttons.
- [`AboutModal.tsx`](./frontend/src/components/AboutModal.tsx): 3-tab modal covering Architecture Overview, Signal Glossary, and $p^*$ Economics.

---

## 9. REST API Reference ([`backend/app.py`](./backend/app.py))

All endpoints run on `http://127.0.0.1:8000` (interactive OpenAPI docs at `/docs`):

| Endpoint | Method | Query / Body | Behavior |
|---|---|---|---|
| `/api/transactions` | `GET` | `persona`, `triage`, `limit` (default `150`) | Sorts `data/test_predictions.csv` by `fraud_probability` descending, merges persisted **SQLite** `review_decisions`, honors two-tier gated `suggested_action`, and returns up to `limit` rows. |
| `/api/metrics` | `GET` | `persona` (optional) | Returns `data/metrics_summary.json` plus dynamically computed `active_hitl` (`reviewed_count`, `total_hitl_cost`, `total_allow_all_cost`, `savings_vs_allow_all`) from SQLite + `review_store`. |
| `/api/explain/{tx_id}` | `GET` | Path `tx_id`, Query `persona` (optional) | Looks up precomputed SHAP values in `data/test_shap_values.npy` (**gray-routed rows only**, remapped via `data/test_shap_indices.npy`), extracts top-3 BFSI reason codes, and computes `expected_loss_allow` vs. `expected_loss_block`. |
| `/api/action` | `POST` | `{"tx_id", "action": "Allow"\|"Hold", "reviewer"}` | Writes verdict to **SQLite** `data/review_decisions.db` (`review_decisions` table, `backend/review_store.py`, upsert) and returns realized INR feedback string. |
| `/api/score_live` | `POST` | `LiveScoreRequest` JSON | **Real two-tier inference**: Tier-1 LightGBM on `data/tier1_lightgbm.txt`; **only gray-band** `0.20–0.85` invokes `data/tier2_xgboost.bin` + fitted calibrator; returns per-stage latency, calibrated probability, `p*`, and final decision. |

---

## 10. Technical Limitations & Engineering Roadmap

### 10.1 Current Limitations
1. **SQLite (not client/server SQL)**: HITL persistence uses **SQLite** (`data/review_decisions.db`, stdlib `sqlite3`, `backend/review_store.py`, table `review_decisions`, WAL + upsert); artifacts remain local CSV/JSON/NPY. No ORM. Horizontal scaling would need PostgreSQL.
2. **Offline Feature & Scoring Prototype**: Streaming features (`velocity_1h`, `card_testing_velocity_60s`, `upi_velocity_60s`, trailing `amount_vs_historical_ratio`) are precomputed offline; `/api/score_live` does real model inference but streaming per-customer history is not backed by a live feature store, and `amount_vs_historical_ratio` on live calls defaults to `1.0` unless supplied.
3. **Calibration Small-Sample Limitation**: calibration (Platt + isotonic on a chronological validation slice, not test) is real; but only **417 total pre-test training frauds**, calibration slice **52**, test **75**; sparse bins; noisy Brier; no guarantee under real base-rate shift. `scale_pos_weight` retained + corrected by calibration. `scale_pos_weight` also inflates Tier-1 score used for 0.20/0.85 gating (Tier-1 not separately calibrated).
4. **Two-Tier Recall Tradeoff**: Tier-1 gating cuts Tier-2 compute ~32× (`3.1%` routed) at a recall cost: end-to-end recall `0.827` vs `0.893` ungated; `11` frauds auto-cleared + `2` routed-missed; two-tier total cost `₹4,72,535` vs `₹91,063` ungated on this synthetic suite. See `metrics_summary.json`.

### 10.2 Production Roadmap
1. **Harden Causal Features**: Online `closed='left'` trailing `amount_vs_historical_ratio` + velocity in a feature store (parity with `expanding().mean().shift(1)`); consider strictly-timestamp-exclusive same-timestamp handling.
2. **Online Feature Store & Train/Serve Parity**: Compute sliding-window velocities (`closed='left'`) and trailing baselines in Redis/Flink using identical feature logic for training backfills and online inference, paired with the serialized `mcc_encoding` artifact.
3. **Scale Persistence & Async Queue**: Move HITL audit ledger from SQLite to PostgreSQL and decouple Tier 1 synchronous auth from Tier 2 deep scoring via Kafka/RabbitMQ using post-auth pre-capture holds or 3DS step-up challenges.
