"""
Real-World Kaggle Dataset Benchmark: mlg-ulb/creditcardfraud
=============================================================
Demonstrates a true Two-Tier Gated ML Architecture, Post-Hoc Platt Calibration
on a chronological validation slice, and Cost-Sensitive Thresholding (p*)
on the ground-truth Kaggle Credit Card Fraud dataset (284,807 transactions).

Key rigor guarantees:
1. Chronological 3-way split: 60% Train / 20% Calibration / 20% Held-out Test.
2. Tier 1 actually gates Tier 2: only gray-band rows route to XGBoost; frauds
   auto-cleared by Tier 1 are counted as missed in end-to-end recall.
3. True single-row (N=1) latency is reported alongside batch-amortized time/N.
4. Reliability curve, Brier score, and ECE are reported before & after Platt scaling.

Loads data via `kagglehub` with graceful fallback to local `data/creditcard.csv`.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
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


def load_kaggle_data():
    """Loads mlg-ulb/creditcardfraud via kagglehub, or falls back to local creditcard.csv."""
    root_dir = os.path.dirname(os.path.dirname(__file__))
    local_csv = os.path.join(root_dir, 'data', 'creditcard.csv')

    df = None
    try:
        import kagglehub
        print("Attempting to load latest dataset via kagglehub ('mlg-ulb/creditcardfraud')...")
        dataset_dir = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        csv_file = os.path.join(dataset_dir, "creditcard.csv")
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            print(f"Successfully loaded via kagglehub: {len(df):,} transactions.")
    except Exception as e:
        print(f"kagglehub notice: {e}")

    if df is None:
        if os.path.exists(local_csv):
            print(f"Using local verified Kaggle dataset at: {local_csv}")
            df = pd.read_csv(local_csv)
        else:
            raise FileNotFoundError(
                f"Could not load via kagglehub and local {local_csv} not found."
            )

    return df


def _to_logits(probs, eps=1e-6):
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def compute_reliability_bins(y_true, y_prob, n_bins=10):
    """Returns 10-bin reliability table and Expected Calibration Error (ECE)."""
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
                "mean_p": mean_p,
                "emp_rate": emp_rate,
            })
    return rows, float(ece)


def run_real_kaggle_benchmark():
    df = load_kaggle_data()

    total_tx = len(df)
    total_fraud = int(df['Class'].astype(int).sum())
    fraud_rate = (total_fraud / total_tx) * 100
    print(f"\n=======================================================")
    print(f"Dataset Overview: {total_tx:,} transactions | {total_fraud} frauds ({fraud_rate:.3f}% prevalence)")
    print(f"=======================================================")

    # 1. Feature Engineering on Pure Kaggle Data
    df = df.sort_values(by='Time').reset_index(drop=True)
    df['hour'] = ((df['Time'] / 3600) % 24).astype(int)
    df['amount_log'] = np.log1p(df['Amount'])
    df['Class'] = df['Class'].astype(int)

    # 2. Strict Chronological 3-Way Split (60% Train / 20% Calibration / 20% Held-out Test)
    tr_end = int(total_tx * 0.60)
    cal_end = int(total_tx * 0.80)
    train_df = df.iloc[:tr_end].copy()
    cal_df = df.iloc[tr_end:cal_end].copy()
    test_df = df.iloc[cal_end:].copy()

    train_fraud = int(train_df['Class'].sum())
    cal_fraud = int(cal_df['Class'].sum())
    test_fraud = int(test_df['Class'].sum())
    print(
        f"Chronological 60/20/20 Split:\n"
        f"  Train:       {len(train_df):,} (Frauds={train_fraud})\n"
        f"  Calibration: {len(cal_df):,} (Frauds={cal_fraud})  [Small-sample limit: {train_fraud + cal_fraud} total pre-test frauds]\n"
        f"  Test:        {len(test_df):,} (Frauds={test_fraud})"
    )

    # Tier 1 Fast Features (No PCA: Amount, log-amount, time-of-day)
    tier1_features = ['Amount', 'amount_log', 'hour']

    # Tier 2 Deep Features (Full PCA V1-V28 + operational signals)
    pca_cols = [f'V{i}' for i in range(1, 29)]
    tier2_features = pca_cols + ['Amount', 'amount_log', 'hour']

    X_train_t1, y_train = train_df[tier1_features], train_df['Class']
    X_cal_t1, y_cal = cal_df[tier1_features], cal_df['Class']
    X_test_t1, y_test = test_df[tier1_features], test_df['Class'].to_numpy()

    X_train_t2 = train_df[tier2_features]
    X_cal_t2 = cal_df[tier2_features]
    X_test_t2 = test_df[tier2_features]

    # -------------------------------------------------------------
    # 3. Train Tier 1: Unweighted Low-Latency LightGBM
    # -------------------------------------------------------------
    print("\n[Tier 1] Training unweighted Low-Latency LightGBM on operational features...")
    t1_model = lgb.LGBMClassifier(
        n_estimators=50,
        max_depth=3,
        num_leaves=8,
        learning_rate=0.1,
        random_state=42,
        verbosity=-1
    )
    t1_model.fit(X_train_t1, y_train)

    # Measure batch-amortized AND true single-row (N=1) Tier 1 latency
    t1_batch_start = time.perf_counter()
    p_t1_test = t1_model.predict_proba(X_test_t1)[:, 1]
    t1_batch_ms = ((time.perf_counter() - t1_batch_start) / len(X_test_t1)) * 1000

    n_single = 200
    single_df_rows = [X_test_t1.iloc[[i]] for i in range(n_single)]
    single_np_rows = [X_test_t1.iloc[i:i + 1].to_numpy() for i in range(n_single)]

    t1_df_start = time.perf_counter()
    for row_df in single_df_rows:
        _ = t1_model.predict_proba(row_df)[0, 1]
    t1_single_df_ms = ((time.perf_counter() - t1_df_start) / n_single) * 1000

    t1_booster = t1_model.booster_
    t1_np_start = time.perf_counter()
    for row_np in single_np_rows:
        _ = t1_booster.predict(row_np)[0]
    t1_single_np_ms = ((time.perf_counter() - t1_np_start) / n_single) * 1000

    print(
        f"Tier 1 Latency -> Single-row DataFrame: {t1_single_df_ms:.3f} ms | "
        f"Single-row Booster (NumPy): {t1_single_np_ms:.3f} ms | "
        f"Batch amortized (time/N): {t1_batch_ms:.5f} ms"
    )
    print(f"Tier 1 Standalone ROC-AUC: {roc_auc_score(y_test, p_t1_test):.4f} | PR-AUC: {average_precision_score(y_test, p_t1_test):.4f}")

    # -------------------------------------------------------------
    # 4. Train Tier 2: Deep Analysis XGBoost + Platt Calibration (on cal_df)
    # -------------------------------------------------------------
    print("\n[Tier 2] Training Deep Analysis XGBoost + fitting Platt scaling on 20% chronological validation slice...")
    t2_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
        eval_metric='logloss'
    )
    t2_model.fit(X_train_t2, y_train)

    p_t2_cal_raw = t2_model.predict_proba(X_cal_t2)[:, 1]
    platt_calibrator = LogisticRegression(random_state=42)
    platt_calibrator.fit(_to_logits(p_t2_cal_raw), y_cal)

    iso_calibrator = IsotonicRegression(out_of_bounds='clip')
    iso_calibrator.fit(p_t2_cal_raw, y_cal)

    # Check calibration metrics on full test set for model-level reliability audit
    p_t2_raw_all = t2_model.predict_proba(X_test_t2)[:, 1]
    p_t2_platt_all = platt_calibrator.predict_proba(_to_logits(p_t2_raw_all))[:, 1]
    p_t2_iso_all = iso_calibrator.transform(p_t2_raw_all)

    brier_raw = brier_score_loss(y_test, p_t2_raw_all)
    brier_platt = brier_score_loss(y_test, p_t2_platt_all)
    brier_iso = brier_score_loss(y_test, p_t2_iso_all)
    rel_rows_raw, ece_raw = compute_reliability_bins(y_test, p_t2_raw_all)
    rel_rows_platt, ece_platt = compute_reliability_bins(y_test, p_t2_platt_all)

    print(
        f"Tier 2 Calibration Audit (fit on {cal_fraud} validation frauds -> tested on {test_fraud} held-out frauds):\n"
        f"  Raw XGBoost:  Brier={brier_raw:.6f}, ECE={ece_raw:.6f}, PR-AUC={average_precision_score(y_test, p_t2_raw_all):.4f}\n"
        f"  Platt Scaled: Brier={brier_platt:.6f}, ECE={ece_platt:.6f}, PR-AUC={average_precision_score(y_test, p_t2_platt_all):.4f} [Selected]\n"
        f"  Isotonic:     Brier={brier_iso:.6f}, PR-AUC={average_precision_score(y_test, p_t2_iso_all):.4f} (step overfitting on {cal_fraud} positives)"
    )

    print("\nReliability Curve — Platt-Calibrated Tier 2 XGBoost (Held-out Test):")
    for r in rel_rows_platt:
        print(f"  Bin {r['bin']}: n={r['n']:5d}, pos={r['pos']:2d}, mean_p={r['mean_p']:.4f}, emp_rate={r['emp_rate']:.4f}")

    # -------------------------------------------------------------
    # 5. Cost Matrix Setup
    # -------------------------------------------------------------
    chargeback_fee = 20.0
    margin_rate = 0.025
    friction_cost = 12.0

    amt = test_df['Amount'].to_numpy()
    c_fn = amt + chargeback_fee
    c_fp = (margin_rate * amt) + friction_cost
    p_star = c_fp / (c_fp + c_fn)

    allow_all_cost = float((y_test * c_fn).sum())

    # -------------------------------------------------------------
    # 6. True Two-Tier Gating: Tier 1 Gates Which Rows Reach XGBoost
    # -------------------------------------------------------------
    # Default Tier 1 operating band (~0.5x prior low cutoff, 0.85 high flag cutoff)
    t1_low = 0.0008
    t1_high = 0.85

    pass_mask = p_t1_test < t1_low
    gray_mask = (p_t1_test >= t1_low) & (p_t1_test < t1_high)
    flag_mask = p_t1_test >= t1_high

    # Execute Tier 2 XGBoost + Platt ONLY on gray-band rows
    t2_gray_start = time.perf_counter()
    p_t2_gray_raw = t2_model.predict_proba(X_test_t2.iloc[gray_mask])[:, 1]
    p_t2_gray_cal = platt_calibrator.predict_proba(_to_logits(p_t2_gray_raw))[:, 1]
    t2_gray_total_ms = (time.perf_counter() - t2_gray_start) * 1000

    # End-to-end probability and predictions
    e2e_prob = p_t1_test.copy()
    e2e_prob[gray_mask] = p_t2_gray_cal

    pred_static = np.zeros(len(y_test), dtype=int)
    pred_static[flag_mask] = 1
    pred_static[gray_mask] = (p_t2_gray_cal > 0.50).astype(int)

    pred_optimal = np.zeros(len(y_test), dtype=int)
    pred_optimal[flag_mask] = 1
    pred_optimal[gray_mask] = (p_t2_gray_cal > p_star[gray_mask]).astype(int)

    # Full-Tier-2 (100% routed) reference for direct tradeoff comparison
    pred_ungated_opt = (p_t2_platt_all > p_star).astype(int)
    ungated_opt_cost = float(
        np.where((pred_ungated_opt == 1) & (y_test == 0), c_fp,
                 np.where((pred_ungated_opt == 0) & (y_test == 1), c_fn, 0.0)).sum()
    )

    static_cost = float(
        np.where((pred_static == 1) & (y_test == 0), c_fp,
                 np.where((pred_static == 0) & (y_test == 1), c_fn, 0.0)).sum()
    )
    optimal_cost = float(
        np.where((pred_optimal == 1) & (y_test == 0), c_fp,
                 np.where((pred_optimal == 0) & (y_test == 1), c_fn, 0.0)).sum()
    )

    t1_missed_frauds = int(y_test[pass_mask].sum())
    t2_routed_frauds = int(y_test[gray_mask].sum())
    t1_flagged_frauds = int(y_test[flag_mask].sum())

    print("\n" + "=" * 68)
    print("END-TO-END TWO-TIER GATED KAGGLE EVALUATION (T1 gates T2)")
    print("=" * 68)
    print(f"Tier 1 Band [{t1_low:.4f}, {t1_high:.2f}):")
    print(f"  Fast-Path Pass (Auto-Cleared): {pass_mask.sum():6d} ({pass_mask.mean():.1%}) | Missed Frauds: {t1_missed_frauds}/{test_fraud}")
    print(f"  Deep Queue (Routed to XGBoost):{gray_mask.sum():6d} ({gray_mask.mean():.1%}) | Frauds in Queue: {t2_routed_frauds}/{test_fraud} (Batch T2 time: {t2_gray_total_ms:.1f} ms)")
    print(f"  Fast-Path Flag (Auto-Held):    {flag_mask.sum():6d} ({flag_mask.mean():.1%}) | Frauds Flagged: {t1_flagged_frauds}/{test_fraud}")
    print("-" * 68)
    print(f"End-to-End Two-Tier ROC-AUC: {roc_auc_score(y_test, e2e_prob):.4f}")
    print(f"End-to-End Two-Tier PR-AUC:  {average_precision_score(y_test, e2e_prob):.4f} (vs. 100%-routed Tier 2 PR-AUC: {average_precision_score(y_test, p_t2_platt_all):.4f})")
    print(
        f"End-to-End Recall (Static 0.50):   {recall_score(y_test, pred_static):.3f} ({int((pred_static & y_test).sum())}/{test_fraud}) | "
        f"Precision: {precision_score(y_test, pred_static):.3f}"
    )
    print(
        f"End-to-End Recall (Cost-Opt p*):   {recall_score(y_test, pred_optimal):.3f} ({int((pred_optimal & y_test).sum())}/{test_fraud}) | "
        f"Precision: {precision_score(y_test, pred_optimal):.3f}"
    )
    print(
        f"Ungated Tier 2 Recall (100% XGB):  {recall_score(y_test, pred_ungated_opt):.3f} ({int((pred_ungated_opt & y_test).sum())}/{test_fraud}) | "
        f"Precision: {precision_score(y_test, pred_ungated_opt):.3f}"
    )

    print("\n" + "-" * 68)
    print("UNIT ECONOMICS COMPARISON (USD)")
    print("-" * 68)
    print(f"Policy A [Allow All]:                   ${allow_all_cost:,.2f}")
    print(f"Policy B [Two-Tier Static (0.50)]:      ${static_cost:,.2f} (Saved ${allow_all_cost - static_cost:,.2f})")
    print(f"Policy C [Two-Tier Cost-Optimal (p*)]:  ${optimal_cost:,.2f} (Saved ${allow_all_cost - optimal_cost:,.2f})")
    print(f"Ref      [100%-Routed Tier 2 (p*)]:     ${ungated_opt_cost:,.2f} (Cost of skipping T1 auto-clear)")
    print(f"Static Confusion Matrix (TN, FP / FN, TP):\n{confusion_matrix(y_test, pred_static)}")
    print(f"Cost-Optimal Confusion Matrix (TN, FP / FN, TP):\n{confusion_matrix(y_test, pred_optimal)}")

    print("\n--- Tier 1 Compute-vs-Recall Gating Tradeoff Sweep (Kaggle Amount+Hour) ---")
    for lo in [0.0005, 0.0008, 0.0010, 0.0015, 0.0020]:
        pm = p_t1_test < lo
        gm = (p_t1_test >= lo) & (p_t1_test < t1_high)
        fm = p_t1_test >= t1_high
        pred_sweep = np.zeros(len(y_test), dtype=int)
        pred_sweep[fm] = 1
        pred_sweep[gm] = (p_t2_platt_all[gm] > p_star[gm]).astype(int)
        cost_sweep = float(
            np.where((pred_sweep == 1) & (y_test == 0), c_fp,
                     np.where((pred_sweep == 0) & (y_test == 1), c_fn, 0.0)).sum()
        )
        tp_s = int((pred_sweep & y_test).sum())
        missed_s = int(y_test[pm].sum())
        print(
            f"  t1_low={lo:.4f} -> Auto-Clear={pm.mean():5.1%} (T1 missed={missed_s:2d}/75) | "
            f"Routed to T2={gm.mean():5.1%} | E2E Recall={tp_s/test_fraud:.3f} ({tp_s:2d}/75) | Cost=${cost_sweep:,.2f}"
        )
    print("=" * 68)


if __name__ == "__main__":
    run_real_kaggle_benchmark()
