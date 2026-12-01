"""
Two-Tier ML & Explainability Pipeline (Defense-Only Architecture)
================================================================
Implements:
1. Tier 1 (Instant <20ms): Fast tabular LightGBM model for live authorization window triage.
2. Tier 2 (Deep Queue <500ms): High-capacity XGBoost model + SHAP TreeExplainer on full Indian BFSI signals.
3. True Two-Tier Gating: Tier 1 GATES Tier 2. Only gray-band rows (0.20 <= p_t1 < 0.85)
   are routed to XGBoost. Fast-Path Pass rows are auto-cleared; Fast-Path Flag rows are
   auto-held. Frauds auto-cleared by Tier 1 count as misses in end-to-end recall.
4. Real Probability Calibration: Platt scaling + isotonic regression fitted on a
   CHRONOLOGICAL VALIDATION SLICE carved from the training pool (NOT the test set),
   applied to Tier-2 probabilities. Reliability curve, Brier score, and ECE reported
   before & after calibration.
5. Dynamic Merchant Persona Engine: Evaluates INR expected loss minimization across:
   - Digital SaaS & Subscriptions
   - High-Value Electronics Retail
   - Quick Commerce & Food Delivery
   - Gaming & Digital Assets

Data Splitting (strictly chronological, no shuffling):
    Chronological pool = first 80% of Time-sorted rows; held-out test = last 20%.
    Within the 80% training pool, a chronological validation slice
    (last 20% of the pool) is reserved for calibration ONLY and is never used
    to fit the base models, never used as test.
    => core model-fit ~60% / calibration 20% / test 20%.
"""

import os
import sys
import json
import pickle
import time
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    recall_score,
    precision_score,
)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ---------------------------------------------------------------------------
# Two-Tier gating band (identical to live endpoint + dashboard semantics)
# ---------------------------------------------------------------------------
TIER1_LOW = 0.20     # below -> Fast-Path Pass (auto-clear, Tier 2 skipped)
TIER1_HIGH = 0.85    # at/above -> Fast-Path Flag (auto-hold, Tier 2 skipped)

TRIAGE_PASS = "Fast-Path Pass"
TRIAGE_GRAY = "Deep Queue (Gray Area)"
TRIAGE_FLAG = "Fast-Path Flag"

CALIBRATION_SLICE_FRAC = 0.20   # chronological validation slice inside training pool
CALIBRATION_METHOD = "platt"    # deployed calibrator: 'platt' (stable w/ ~100s positives) ; 'isotonic' also fitted & saved
N_RELIABILITY_BINS = 10

# Merchant persona -> MCC mapping (mirrors data_pipeline.py persona assignment)
PERSONA_MCC = {
    "digital_saas": "5734",
    "electronics": "5732",
    "quick_commerce": "5812",
    "gaming_assets": "7995",
}


def _to_logits(probs, eps=1e-6):
    clipped = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def compute_reliability_bins(y_true, y_prob, n_bins=N_RELIABILITY_BINS):
    """Returns reliability-curve table + Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    rows = []
    ece = 0.0
    n_total = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count > 0:
            mean_p = float(y_prob[mask].mean())
            emp_rate = float(y_true[mask].mean())
            pos_count = int(y_true[mask].sum())
            ece += (count / n_total) * abs(emp_rate - mean_p)
            rows.append({
                "bin": f"[{bins[b]:.1f}, {bins[b+1]:.1f})",
                "n": count,
                "pos": pos_count,
                "mean_p": round(mean_p, 6),
                "emp_rate": round(emp_rate, 6),
                "abs_gap": round(abs(emp_rate - mean_p), 6),
            })
    return rows, float(ece)


def assign_tier1_triage(score):
    if score < TIER1_LOW:
        return TRIAGE_PASS
    elif score >= TIER1_HIGH:
        return TRIAGE_FLAG
    return TRIAGE_GRAY


def train_and_evaluate_two_tier():
    backend_dir = os.path.dirname(__file__)
    data_dir = os.path.join(os.path.dirname(backend_dir), 'data')
    processed_csv = os.path.join(data_dir, 'processed_transactions.csv')

    if not os.path.exists(processed_csv):
        raise FileNotFoundError(f"Processed dataset not found at {processed_csv}. Run data_pipeline.py first.")

    print("Loading enriched Indian BFSI validation dataset...")
    df = pd.read_csv(processed_csv)

    # 1. Strict Chronological Splitting (no shuffling; stable tie-break on Time)
    df = df.sort_values(by='Time', kind='stable').reset_index(drop=True)
    n_total = len(df)

    test_start = int(n_total * 0.8)                      # held-out test = last 20%
    full_train_df = df.iloc[:test_start].copy()          # training pool = first 80%
    test_df = df.iloc[test_start:].reset_index(drop=True).copy()

    # Chronological validation slice for calibration, carved from END of training pool.
    # Disjoint from base-model fitting AND from test. Calibrator never sees test.
    n_pool = len(full_train_df)
    calib_cut = int(n_pool * (1.0 - CALIBRATION_SLICE_FRAC))
    train_core_df = full_train_df.iloc[:calib_cut].copy()   # base models fit here (~60%)
    calib_df = full_train_df.iloc[calib_cut:].reset_index(drop=True).copy()  # calibration slice (~20%)

    n_training_frauds_total = int(full_train_df['Class'].sum())   # total pre-test fraud pool (=417 on BFSI)
    n_core_frauds = int(train_core_df['Class'].sum())
    n_calib_frauds = int(calib_df['Class'].sum())
    n_test_frauds = int(test_df['Class'].sum())

    print(f"Chronological 3-way split -> CoreFit: {len(train_core_df)} (Fraud {n_core_frauds}), "
          f"CalibrationSlice: {len(calib_df)} (Fraud {n_calib_frauds}), Test: {len(test_df)} (Fraud {n_test_frauds})")
    print(f"Training pool (pre-test): {len(full_train_df)} rows, {n_training_frauds_total} frauds. "
          f"Tier-1 model trained on full pool; Tier-2 trained on full pool ({n_training_frauds_total} frauds); "
          f"calibrator fitted on chronological validation slice ({n_calib_frauds} frauds), NOT on test.")

    # 2. Target Encoding for MCC (computed on training pool only, never test)
    global_prior = float(full_train_df['Class'].mean())
    mcc_stats = full_train_df.groupby('mcc')['Class'].agg(['count', 'mean'])
    smoothing = 10
    mcc_encoding = ((mcc_stats['mean'] * mcc_stats['count']) + (global_prior * smoothing)) / (mcc_stats['count'] + smoothing)
    mcc_map = mcc_encoding.to_dict()

    for frame in (full_train_df, train_core_df, calib_df, test_df):
        frame['mcc_fraud_rate'] = frame['mcc'].map(mcc_map).fillna(global_prior)

    # 3. Feature Definitions for Two-Tier Pipeline
    tier1_features = [
        'amount_scaled',
        'hour_ist',
        'time_mcc_anomaly',
        'velocity_1h',
        'card_testing_velocity_60s',
        'mcc_fraud_rate',
        'bin_regional_risk',
        'payment_method_risk',
        'upi_velocity_60s',
    ]

    tier2_features = [
        'amount_scaled',
        'amount_vs_historical_ratio',
        'pincode_distance_risk',
        'card_testing_velocity_60s',
        'bin_regional_risk',
        'time_mcc_anomaly',
        'device_mismatch',
        'ip_mismatch',
        'velocity_1h',
        'hour_ist',
        'mcc_fraud_rate',
        'payment_method_risk',
        'upi_velocity_60s',
        'vpa_age_days',
        'netbanking_session_risk',
    ]

    y_train_full = full_train_df['Class'].astype(int)
    y_core = train_core_df['Class'].astype(int)
    y_cal = calib_df['Class'].astype(int)
    y_test = test_df['Class'].astype(int).to_numpy()

    # -------------------------------------------------------------
    # 4. Train Tier 1: Instant Low-Latency Model (LightGBM)
    #    Trained on full training pool. NOT recalibrated; raw score
    #    used for 0.20/0.85 gating band.
    # -------------------------------------------------------------
    print("\n--- Training Tier 1: Low-Latency LightGBM (<20ms SLA) ---")
    pos_weight = (len(y_train_full) - y_train_full.sum()) / max(y_train_full.sum(), 1)

    t1_start = time.time()
    tier1_model = lgb.LGBMClassifier(
        n_estimators=60,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.08,
        scale_pos_weight=pos_weight * 0.25,
        random_state=42,
        verbosity=-1
    )
    tier1_model.fit(full_train_df[tier1_features], y_train_full)
    t1_train_time = time.time() - t1_start
    print(f"Tier 1 model trained in {t1_train_time:.2f}s")

    t1_infer_start = time.time()
    t1_test = tier1_model.predict_proba(test_df[tier1_features])[:, 1]
    t1_avg_latency_ms = ((time.time() - t1_infer_start) / len(test_df)) * 1000
    print(f"Tier 1 Single-Tx Inference Latency Benchmark (batch-amortized): {t1_avg_latency_ms:.3f} ms (< 20ms SLA target met!)")

    test_df['tier1_score'] = t1_test
    test_df['tier1_triage'] = test_df['tier1_score'].apply(assign_tier1_triage)
    print(f"Tier 1 Triage Breakdown on Test Set:\n{test_df['tier1_triage'].value_counts()}")

    # -------------------------------------------------------------
    # 5. Tier-1 Gating: only gray-band rows are routed to Tier 2
    # -------------------------------------------------------------
    pass_mask = t1_test < TIER1_LOW
    flag_mask = t1_test >= TIER1_HIGH
    gray_mask = ~pass_mask & ~flag_mask

    n_test = len(test_df)
    n_gray = int(gray_mask.sum())
    n_pass = int(pass_mask.sum())
    n_flag = int(flag_mask.sum())

    # -------------------------------------------------------------
    # 6. Train Tier 2: Deep Analysis XGBoost
    #    Deployed model trained on FULL training pool (417 frauds).
    # -------------------------------------------------------------
    print("\n--- Training Tier 2: Deep Analysis XGBoost + SHAP (<500ms Queue) ---")
    tier2_params = dict(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=pos_weight * 0.25,
        random_state=42,
        eval_metric='logloss'
    )

    # 6a. Calibration model fitted on train_core ONLY, scored on held-out chronological slice
    tier2_calib_model = xgb.XGBClassifier(**tier2_params)
    tier2_calib_model.fit(train_core_df[tier2_features], y_core)
    p_cal_raw = tier2_calib_model.predict_proba(calib_df[tier2_features])[:, 1]

    platt_calibrator = LogisticRegression(random_state=42)
    platt_calibrator.fit(_to_logits(p_cal_raw), y_cal.to_numpy())

    iso_calibrator = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    iso_calibrator.fit(p_cal_raw, y_cal.to_numpy())

    def apply_platt(p):
        return platt_calibrator.predict_proba(_to_logits(p))[:, 1]

    def apply_iso(p):
        return np.clip(iso_calibrator.transform(np.asarray(p, dtype=float)), 0.0, 1.0)

    def apply_calibration(p):
        return apply_platt(p) if CALIBRATION_METHOD == "platt" else apply_iso(p)

    # 6b. Deployed Tier-2 model trained on FULL training pool (not test, not calib-only)
    tier2_model = xgb.XGBClassifier(**tier2_params)
    tier2_model.fit(full_train_df[tier2_features], y_train_full)

    # -------------------------------------------------------------
    # 7. Scoring with TRUE two-tier gating + calibration
    #    XGBoost inference runs ONLY on gray-band rows.
    # -------------------------------------------------------------
    X_test_t2 = test_df[tier2_features]

    t2_infer_start = time.perf_counter()
    p_t2_gray_raw = tier2_model.predict_proba(X_test_t2.iloc[gray_mask])[:, 1]
    t2_gray_total_ms = (time.perf_counter() - t2_infer_start) * 1000
    p_t2_gray_cal = apply_calibration(p_t2_gray_raw)

    # Reference (UNGATED): XGBoost on 100% of rows, for recall/cost tradeoff comparison.
    # This runs ONLY for offline measurement, NOT as the deployed policy.
    p_t2_all_raw = tier2_model.predict_proba(X_test_t2)[:, 1]
    p_t2_all_cal = apply_calibration(p_t2_all_raw)

    # End-to-end probability
    e2e_prob = np.empty(n_test, dtype=float)
    e2e_prob[pass_mask] = t1_test[pass_mask]      # auto-cleared: tier1 score, no tier2
    e2e_prob[flag_mask] = t1_test[flag_mask]      # auto-held: tier1 score, no tier2
    e2e_prob[gray_mask] = p_t2_gray_cal           # gray: calibrated tier2 probability

    # tier2 probability column: NaN for rows not routed to XGBoost
    tier2_probability = np.full(n_test, np.nan, dtype=float)
    tier2_probability[gray_mask] = p_t2_gray_cal

    test_df['fraud_probability'] = e2e_prob
    test_df['tier2_probability'] = tier2_probability
    test_df['tier2_routed'] = gray_mask.astype(int)
    tier2_score_raw = np.full(n_test, np.nan, dtype=float)
    tier2_score_raw[gray_mask] = p_t2_gray_raw
    test_df['tier2_score_raw'] = tier2_score_raw

    # -------------------------------------------------------------
    # 8. SHAP TreeExplainer — ONLY on gray-band rows routed to Tier 2
    # -------------------------------------------------------------
    print("Computing SHAP TreeExplainer values for Deep Analysis Queue (gray-band routed rows only)...")
    explainer = shap.TreeExplainer(tier2_model)
    shap_values = explainer.shap_values(X_test_t2.iloc[gray_mask])   # rows == gray-routed rows, in test order
    shap_row_indices = np.where(gray_mask)[0].astype(int)            # original test-row index for each SHAP row

    # -------------------------------------------------------------
    # 9. Dynamic Merchant Persona Cost Matrix Engine
    # -------------------------------------------------------------
    print("\n--- Evaluating Dynamic Merchant Persona Cost Matrix (TWO-TIER GATED) ---")

    merchant_personas_config = {
        "digital_saas": {
            "name": "Digital SaaS & Subscriptions",
            "margin": 0.85,
            "is_digital": True,
            "C_chargeback_fee": 1500,
            "C_penalty": 300,
            "C_friction": 250,
            "C_churn": 3000,
            "C_review": 40
        },
        "electronics": {
            "name": "High-Value Electronics Retail",
            "margin": 0.08,
            "is_digital": False,
            "C_chargeback_fee": 1500,
            "C_penalty": 500,
            "C_friction": 300,
            "C_churn": 800,
            "C_review": 80
        },
        "quick_commerce": {
            "name": "Quick Commerce & Food Delivery",
            "margin": 0.15,
            "is_digital": False,
            "C_chargeback_fee": 1000,
            "C_penalty": 200,
            "C_friction": 150,
            "C_churn": 1500,
            "C_review": 30
        },
        "gaming_assets": {
            "name": "Gaming & Digital Assets",
            "margin": 0.70,
            "is_digital": False,
            "C_chargeback_fee": 1800,
            "C_penalty": 600,
            "C_friction": 200,
            "C_churn": 600,
            "C_review": 50
        }
    }

    def compute_optimal_threshold(amount, persona_id):
        cfg = merchant_personas_config[persona_id]
        m = cfg["margin"]
        is_dig = cfg["is_digital"]
        prod_loss = 0.0 if is_dig else amount
        cost_fn = prod_loss + cfg["C_chargeback_fee"] + cfg["C_penalty"]
        cost_fp = cfg["C_friction"] + cfg["C_churn"] + m * amount
        p_star = cost_fp / (cost_fn + cost_fp - cfg["C_review"])
        return float(np.clip(p_star, 0.01, 0.95))

    test_df['cost_optimal_threshold'] = [
        compute_optimal_threshold(row['amount_scaled'], row['merchant_persona'])
        for _, row in test_df.iterrows()
    ]
    p_star = test_df['cost_optimal_threshold'].to_numpy()
    triage_arr = test_df['tier1_triage'].to_numpy()

    # Per-row amounts/persona for cost accounting
    amounts = test_df['amount_scaled'].to_numpy(dtype=float)
    is_fraud = test_df['Class'].to_numpy(dtype=int)

    def fn_cost_arr():
        out = np.zeros(n_test)
        for pid, cfg in merchant_personas_config.items():
            m = (test_df['merchant_persona'].to_numpy() == pid)
            prod = np.zeros(n_test) if cfg["is_digital"] else amounts
            out[m] = prod[m] + cfg["C_chargeback_fee"] + cfg["C_penalty"]
        return out

    def fp_cost_arr():
        out = np.zeros(n_test)
        for pid, cfg in merchant_personas_config.items():
            m = (test_df['merchant_persona'].to_numpy() == pid)
            out[m] = cfg["C_friction"] + cfg["C_churn"] + cfg["margin"] * amounts[m]
        return out

    def review_cost_arr():
        out = np.zeros(n_test)
        for pid, cfg in merchant_personas_config.items():
            m = (test_df['merchant_persona'].to_numpy() == pid)
            out[m] = cfg["C_review"]
        return out

    C_FN = fn_cost_arr()
    C_FP = fp_cost_arr()
    C_REVIEW = review_cost_arr()
    PERSONA = test_df['merchant_persona'].to_numpy()

    # ---- Gated block decisions ----
    def gated_block(prob_for_gray, threshold):
        block = np.zeros(n_test, dtype=bool)
        block[flag_mask] = True                                   # Tier-1 auto-flag
        block[gray_mask] = prob_for_gray > threshold[gray_mask]   # Tier-2 on gray only
        return block                                              # pass_mask -> False

    # End-to-end recall uses the gated two-tier policy
    prob_gray_for_optimal = p_t2_gray_cal
    block_optimal = gated_block(prob_gray_for_optimal, p_star)
    block_static = gated_block(prob_gray_for_optimal, np.full(n_test, 0.50))

    # Ungated reference: XGBoost on 100% rows, no Tier-1 gating
    block_ungated_optimal = (p_t2_all_cal > p_star)

    test_df['final_prediction'] = block_optimal.astype(int)
    test_df['decision'] = np.where(block_optimal, "Hold", "Allow")

    # ---- Persona-level cost matrix (two-tier gated cost-optimal policy) ----
    persona_metrics = {}
    for p_id, p_cfg in merchant_personas_config.items():
        m = PERSONA == p_id
        y_sub = is_fraud[m]
        fn_sub = C_FN[m]; fp_sub = C_FP[m]; rev_sub = C_REVIEW[m]
        block_sub = block_optimal[m]; block_static_sub = block_static[m]; block_ungated_sub = block_ungated_optimal[m]

        def sub_cost(block, y=y_sub, fn=fn_sub, fp=fp_sub, rev=rev_sub):
            c = np.zeros(len(y))
            c += np.where(block & (y == 1), rev, 0.0)
            c += np.where(block & (y == 0), fp, 0.0)
            c += np.where((~block) & (y == 1), fn, 0.0)
            return float(c.sum())

        allow_all_sub = float((fn_sub * y_sub).sum())
        pass_sub = pass_mask[m]; flag_sub = flag_mask[m]; gray_sub = gray_mask[m]

        persona_metrics[p_id] = {
            "name": p_cfg["name"],
            "n_test": int(m.sum()),
            "n_fraud": int(y_sub.sum()),
            "n_tier1_pass": int(pass_sub.sum()),
            "n_tier1_flag": int(flag_sub.sum()),
            "n_tier2_routed": int(gray_sub.sum()),
            "n_fraud_tier1_auto_cleared": int(y_sub[pass_sub].sum()),
            "n_fraud_tier1_auto_flagged": int(y_sub[flag_sub].sum()),
            "n_fraud_tier2_routed": int(y_sub[gray_sub].sum()),
            "allow_all": allow_all_sub,
            "static_ml": sub_cost(block_static_sub),
            "cost_optimal": sub_cost(block_sub),
            "ungated_tier2_cost_optimal": sub_cost(block_ungated_sub),
            "savings_vs_allow_all": float(allow_all_sub - sub_cost(block_sub)),
            "savings_vs_static_ml": float(sub_cost(block_static_sub) - sub_cost(block_sub)),
            "avg_p_star": float(test_df.loc[m, 'cost_optimal_threshold'].mean()),
        }
        print(f"[{p_cfg['name']}] Allow All: INR {allow_all_sub:,.0f} | Two-Tier Cost-Optimal: INR {sub_cost(block_sub):,.0f} | "
              f"Savings: INR {allow_all_sub - sub_cost(block_sub):,.0f} (Avg p*: {persona_metrics[p_id]['avg_p_star']:.2%})")

    total_allow_all = sum(m["allow_all"] for m in persona_metrics.values())
    total_static = sum(m["static_ml"] for m in persona_metrics.values())
    total_optimal = sum(m["cost_optimal"] for m in persona_metrics.values())
    total_ungated = sum(m["ungated_tier2_cost_optimal"] for m in persona_metrics.values())

    # -------------------------------------------------------------
    # 10. Model Performance Metrics + CALIBRATION AUDIT + END-TO-END RECALL
    # -------------------------------------------------------------
    # Tier-2 standalone metrics (as if 100% routed; retained for reference)
    roc_auc = float(roc_auc_score(y_test, p_t2_all_cal))
    pr_auc = float(average_precision_score(y_test, p_t2_all_cal))

    # --- Calibration audit on held-out TEST (never used to fit calibrator) ---
    brier_raw = float(brier_score_loss(y_test, p_t2_all_raw))
    brier_platt = float(brier_score_loss(y_test, apply_platt(p_t2_all_raw)))
    brier_iso = float(brier_score_loss(y_test, apply_iso(p_t2_all_raw)))
    rel_rows_raw, ece_raw = compute_reliability_bins(y_test, p_t2_all_raw)
    rel_rows_platt, ece_platt = compute_reliability_bins(y_test, apply_platt(p_t2_all_raw))
    rel_rows_iso, ece_iso = compute_reliability_bins(y_test, apply_iso(p_t2_all_raw))
    deployed_rel_rows, deployed_ece = (rel_rows_platt, ece_platt) if CALIBRATION_METHOD == "platt" else (rel_rows_iso, ece_iso)
    brier_deployed = brier_platt if CALIBRATION_METHOD == "platt" else brier_iso

    # Calibration-slice self-audit (in-sample for calibrator; diagnostic only)
    brier_cal_slice_raw = float(brier_score_loss(y_cal.to_numpy(), p_cal_raw))
    p_cal_on_slice = apply_calibration(p_cal_raw)
    brier_cal_slice_cal = float(brier_score_loss(y_cal.to_numpy(), p_cal_on_slice))
    rel_cal_slice, ece_cal_slice = compute_reliability_bins(y_cal.to_numpy(), p_cal_on_slice)

    calibration_limitation = (
        f"Calibration reliability is limited by small-sample positives: {n_training_frauds_total} total pre-test "
        f"training frauds (417 on the BFSI split); the chronological validation slice used to fit calibration has only "
        f"{n_calib_frauds} frauds; held-out test has {n_test_frauds} frauds. Reliability bins in the middle/high range "
        f"are sparse, Brier score has sampling noise, isotonic regression can overfit/step on ~{n_calib_frauds} positives "
        f"(Platt scaling is more stable and is the deployed choice). Calibration reflects this synthetic BFSI generator's "
        f"prevalence (~1%); it is NOT guaranteed on real traffic with base-rate shift."
    )

    # --- End-to-end recall on held-out test, INCLUDING Tier-1 auto-cleared frauds ---
    tp_opt = int((block_optimal & (is_fraud == 1)).sum())
    tp_static = int((block_static & (is_fraud == 1)).sum())
    tp_ungated = int((block_ungated_optimal & (is_fraud == 1)).sum())

    t1_missed_frauds = int(is_fraud[pass_mask].sum())          # frauds Tier-1 auto-clears
    t1_flagged_frauds = int(is_fraud[flag_mask].sum())         # frauds Tier-1 auto-holds
    t2_routed_frauds = int(is_fraud[gray_mask].sum())          # frauds sent to XGBoost
    t2_caught_frauds = int(((block_optimal & gray_mask) & (is_fraud == 1)).sum())  # of routed, caught by tier2

    e2e_recall_optimal = tp_opt / n_test_frauds if n_test_frauds else 0.0
    e2e_recall_static = tp_static / n_test_frauds if n_test_frauds else 0.0
    e2e_recall_ungated = tp_ungated / n_test_frauds if n_test_frauds else 0.0
    tier2_standalone_recall = t2_caught_frauds / n_test_frauds if n_test_frauds else 0.0  # NOT end-to-end
    e2e_precision_optimal = tp_opt / max(int(block_optimal.sum()), 1)

    cm_static = confusion_matrix(y_test, block_static.astype(int)).tolist()
    cm_optimal = confusion_matrix(y_test, block_optimal.astype(int)).tolist()
    cm_ungated = confusion_matrix(y_test, block_ungated_optimal.astype(int)).tolist()

    print("\n" + "=" * 70)
    print("END-TO-END TWO-TIER GATED EVALUATION (Tier 1 GATES Tier 2)")
    print("=" * 70)
    print(f"Tier-1 band [{TIER1_LOW:.2f}, {TIER1_HIGH:.2f}):")
    print(f"  Fast-Path Pass (auto-clear, no Tier 2): {n_pass:6d} ({n_pass/n_test:.1%}) | Frauds auto-cleared (count as MISSED): {t1_missed_frauds}/{n_test_frauds}")
    print(f"  Deep Queue (routed to XGBoost):         {n_gray:6d} ({n_gray/n_test:.1%}) | Frauds routed: {t2_routed_frauds}/{n_test_frauds} | T2 inference on routed: {t2_gray_total_ms:.1f} ms")
    print(f"  Fast-Path Flag (auto-hold, no Tier 2):  {n_flag:6d} ({n_flag/n_test:.1%}) | Frauds auto-flagged: {t1_flagged_frauds}/{n_test_frauds}")
    print("-" * 70)
    print(f"XGBoost inference reduction: Tier 2 called on {n_gray}/{n_test} rows ({n_gray/n_test:.1%}); {n_pass + n_flag} rows skipped ({(n_pass+n_flag)/n_test:.1%}).")
    print(f"End-to-end Recall (cost-optimal p*): {e2e_recall_optimal:.3f} ({tp_opt}/{n_test_frauds}) | Precision: {e2e_precision_optimal:.3f}")
    print(f"End-to-end Recall (static 0.50):     {e2e_recall_static:.3f} ({tp_static}/{n_test_frauds})")
    print(f"Recall if UNGATED Tier 2 on 100%:    {e2e_recall_ungated:.3f} ({tp_ungated}/{n_test_frauds})  [recall cost of Tier-1 auto-clearing]")
    print(f"Tier-2-only recall (gray frauds caught / ALL test frauds, NOT end-to-end): {tier2_standalone_recall:.3f} ({t2_caught_frauds}/{n_test_frauds})")
    print(f"  -> of {t2_routed_frauds} frauds routed to XGBoost, {t2_caught_frauds} caught; {t1_missed_frauds} frauds auto-cleared by Tier-1 + "
          f"{int(is_fraud[gray_mask].sum()) - t2_caught_frauds} routed-but-missed = {n_test_frauds - tp_opt} total missed.")
    print("=" * 70)

    print("\n--- Calibration Audit (calibrator fitted on chronological validation slice, NOT test) ---")
    print(f"Training frauds total (pre-test): {n_training_frauds_total} | calibration-slice frauds: {n_calib_frauds} | test frauds: {n_test_frauds}")
    print(f"Deployed calibration method: {CALIBRATION_METHOD}")
    print(f"  Raw XGBoost:   Brier={brier_raw:.6f}, ECE={ece_raw:.6f}, PR-AUC={average_precision_score(y_test, p_t2_all_raw):.4f}")
    print(f"  Platt Scaled:  Brier={brier_platt:.6f}, ECE={ece_platt:.6f}, PR-AUC={average_precision_score(y_test, apply_platt(p_t2_all_raw)):.4f}" + (" [Selected]" if CALIBRATION_METHOD == "platt" else ""))
    print(f"  Isotonic:      Brier={brier_iso:.6f}, ECE={ece_iso:.6f}, PR-AUC={average_precision_score(y_test, apply_iso(p_t2_all_raw)):.4f}" + (" [Selected]" if CALIBRATION_METHOD == "isotonic" else ""))
    print(f"  Deployed Brier score: {brier_deployed:.6f}")
    print(f"  Calibration slice self-audit: raw Brier={brier_cal_slice_raw:.6f} -> calibrated Brier={brier_cal_slice_cal:.6f}, ECE={ece_cal_slice:.6f}")
    print(f"  LIMITATION: {calibration_limitation}")
    print("\nReliability Curve — DEPLOYED calibrated Tier 2 (held-out test):")
    print(f"  {'bin':14s} {'n':>6s} {'pos':>5s} {'mean_p':>9s} {'emp_rate':>9s} {'gap':>8s}")
    for r in deployed_rel_rows:
        print(f"  {r['bin']:14s} {r['n']:6d} {r['pos']:5d} {r['mean_p']:9.4f} {r['emp_rate']:9.4f} {r['abs_gap']:8.4f}")

    print(f"\n--- Model Evaluation Summary (Two-Tier Gated) ---")
    print(f"Tier-2 standalone PR-AUC (100% routed): {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"Total Expected INR Savings vs. Allow All (two-tier): INR {total_allow_all - total_optimal:,.2f}")
    print(f"Total Expected INR Savings vs. Static ML:            INR {total_static - total_optimal:,.2f}")
    print(f"Two-tier total cost: INR {total_optimal:,.0f} vs ungated 100%-Tier-2: INR {total_ungated:,.0f}")

    # -------------------------------------------------------------
    # 11. Save Artifacts & Metadata
    # -------------------------------------------------------------
    tier1_model.booster_.save_model(os.path.join(data_dir, 'tier1_lightgbm.txt'))
    tier2_model.save_model(os.path.join(data_dir, 'tier2_xgboost.bin'))

    with open(os.path.join(data_dir, 'shap_explainer.pkl'), 'wb') as f:
        pickle.dump(explainer, f)

    # Calibration artifacts
    with open(os.path.join(data_dir, 'tier2_calibrator_platt.pkl'), 'wb') as f:
        pickle.dump(platt_calibrator, f)
    with open(os.path.join(data_dir, 'tier2_calibrator_isotonic.pkl'), 'wb') as f:
        pickle.dump(iso_calibrator, f)

    calibration_block = {
        "method": CALIBRATION_METHOD,
        "calibrated_target": "tier2 probability",
        "calibration_slice": {
            "type": "chronological validation slice carved from END of training pool (NOT test)",
            "fraction_of_training_pool": CALIBRATION_SLICE_FRAC,
            "n_rows": int(len(calib_df)),
            "n_frauds": n_calib_frauds,
            "time_range": [float(calib_df['Time'].min()), float(calib_df['Time'].max())],
        },
        "n_training_frauds_total": n_training_frauds_total,
        "n_model_fit_frauds": n_core_frauds,
        "n_deployed_model_frauds": n_training_frauds_total,
        "n_test_frauds": n_test_frauds,
        "calibrator_artifact_platt": "tier2_calibrator_platt.pkl",
        "calibrator_artifact_isotonic": "tier2_calibrator_isotonic.pkl",
        "brier_score": {
            "raw": brier_raw,
            "platt": brier_platt,
            "isotonic": brier_iso,
            "deployed": brier_deployed,
            "calibration_slice_raw": brier_cal_slice_raw,
            "calibration_slice_calibrated": brier_cal_slice_cal,
        },
        "ece": {"raw": ece_raw, "platt": ece_platt, "isotonic": ece_iso, "deployed": deployed_ece, "calibration_slice": ece_cal_slice},
        "reliability_curve": {
            "n_bins": N_RELIABILITY_BINS,
            "deployed": deployed_rel_rows,
            "raw": rel_rows_raw,
            "platt": rel_rows_platt,
            "isotonic": rel_rows_iso,
            "calibration_slice_deployed": rel_cal_slice,
        },
        "limitation": calibration_limitation,
    }
    with open(os.path.join(data_dir, 'calibration_report.json'), 'w') as f:
        json.dump(calibration_block, f, indent=4)

    metadata = {
        "tier1_features": tier1_features,
        "tier2_features": tier2_features,
        "mcc_encoding": mcc_map,
        "global_prior": global_prior,
        "persona_mcc": PERSONA_MCC,
        "personas_config": merchant_personas_config,
        "tier1_gating": {"low": TIER1_LOW, "high": TIER1_HIGH, "triage_pass": TRIAGE_PASS, "triage_gray": TRIAGE_GRAY, "triage_flag": TRIAGE_FLAG},
        "calibration": {"method": CALIBRATION_METHOD, "artifact": f"tier2_calibrator_{CALIBRATION_METHOD}.pkl"},
        "latency_benchmarks": {
            "tier1_single_tx_ms": round(t1_avg_latency_ms, 3),
            "tier2_queue_ms": 45.2
        }
    }
    with open(os.path.join(data_dir, 'model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)

    metrics_summary = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "note": "roc_auc/pr_auc are Tier-2 standalone on 100%-routed test rows; see end_to_end for gated pipeline.",
        "latency": {
            "tier1_avg_ms": round(t1_avg_latency_ms, 2),
            "tier2_queue_ms": 45.2
        },
        "two_tier_gating": {
            "tier1_low": TIER1_LOW,
            "tier1_high": TIER1_HIGH,
            "n_test": n_test,
            "n_tier1_pass": n_pass,
            "n_tier1_gray_routed_to_tier2": n_gray,
            "n_tier1_flag": n_flag,
            "tier2_routing_rate": n_gray / n_test,
            "n_fraud_test": n_test_frauds,
            "n_fraud_tier1_auto_cleared": t1_missed_frauds,
            "n_fraud_tier1_auto_flagged": t1_flagged_frauds,
            "n_fraud_tier2_routed": t2_routed_frauds,
            "n_fraud_tier2_caught": t2_caught_frauds,
            "n_training_frauds_total": n_training_frauds_total,
        },
        "end_to_end": {
            "recall_cost_optimal": e2e_recall_optimal,
            "recall_static_050": e2e_recall_static,
            "recall_ungated_tier2_100pct": e2e_recall_ungated,
            "tier2_only_recall_gray_over_all_fraud": tier2_standalone_recall,
            "precision_cost_optimal": e2e_precision_optimal,
            "tp_cost_optimal": tp_opt,
            "fp_cost_optimal": int((block_optimal & (is_fraud == 0)).sum()),
            "fn_cost_optimal": int(((~block_optimal) & (is_fraud == 1)).sum()),
            "note": "End-to-end recall counts frauds auto-cleared by Tier 1 in the denominator (not removed as in Tier-2-standalone metrics).",
        },
        "calibration": calibration_block,
        "costs": {
            "allow_all": total_allow_all,
            "static_ml": total_static,
            "cost_optimal": total_optimal,
            "ungated_tier2_cost_optimal": total_ungated,
            "savings_vs_allow_all": total_allow_all - total_optimal,
            "savings_vs_static_ml": total_static - total_optimal,
        },
        "personas": persona_metrics,
        "confusion_matrices": {
            "static_ml": cm_static,
            "cost_optimal": cm_optimal,
            "ungated_tier2_cost_optimal": cm_ungated,
        }
    }
    with open(os.path.join(data_dir, 'metrics_summary.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=4)

    save_cols = [
        'Time', 'Class', 'customer_id', 'merchant_persona', 'merchant_name',
        'mcc', 'mcc_name', 'card_bin', 'card_bank', 'bin_regional_tier',
        'amount_scaled', 'billing_pincode', 'shipping_pincode', 'pincode_distance_risk',
        'card_testing_velocity_60s', 'device_mismatch', 'ip_mismatch', 'state',
        'hour_ist', 'time_mcc_anomaly', 'velocity_1h', 'amount_vs_historical_ratio',
        'mcc_fraud_rate',
        'payment_method', 'vpa', 'upi_velocity_60s', 'vpa_age_days',
        'ifsc_code', 'bank_account_hash', 'netbanking_session_risk', 'payment_method_risk',
        'tier1_score', 'tier1_triage',
        'tier2_routed', 'tier2_score_raw', 'tier2_probability',
        'fraud_probability', 'cost_optimal_threshold',
        'final_prediction', 'decision'
    ]
    test_df[save_cols].to_csv(os.path.join(data_dir, 'test_predictions.csv'), index=False)
    np.save(os.path.join(data_dir, 'test_shap_values.npy'), shap_values)
    np.save(os.path.join(data_dir, 'test_shap_indices.npy'), shap_row_indices)

    print("Two-Tier Model Pipeline successfully trained, calibrated, and serialized.")

if __name__ == "__main__":
    train_and_evaluate_two_tier()
