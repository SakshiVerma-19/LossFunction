"""
FastAPI Backend Server — Transaction Fraud Risk Scorer (Defense-Only)
====================================================================
Implements:
1. Live TWO-TIER scoring endpoint (/api/score_live) with REAL inference:
   - Tier 1 LightGBM (`data/tier1_lightgbm.txt`) for instant triage (<20ms).
   - Tier 1 GATES Tier 2: only gray-band rows (0.20 <= p_t1 < 0.85) invoke Tier 2.
   - Tier 2 XGBoost (`data/tier2_xgboost.bin`) + post-hoc probability CALIBRATION
     (Platt scaling `data/tier2_calibrator_platt.pkl`, fitted on a chronological
     validation slice, NOT test). Latency metrics (<20ms Tier 1, <500ms Tier 2).
2. Persona-aware transaction queue (/api/transactions?persona=...), honoring
   real two-tier gating (Fast-Path Pass auto-clear / Fast-Path Flag auto-hold).
3. Persona-aware metrics summary (/api/metrics?persona=...), honoring gating.
4. Human-in-the-Loop decision review (/api/action) persisted to SQLITE
   (`data/review_decisions.db`, table `review_decisions`) with real-time unit economics.
5. SHAP explainability with Indian BFSI reason codes (/api/explain/{tx_id}).
"""

import os
import time
import json
import pickle
import numpy as np
import pandas as pd
from typing import Optional

import lightgbm as lgb
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from backend.review_store import (
        init_db, upsert_decision, get_decision, get_all_decisions, count_decisions, normalize_decision, db_path,
    )
except ImportError:  # running as a script inside backend/
    from review_store import (
        init_db, upsert_decision, get_decision, get_all_decisions, count_decisions, normalize_decision, db_path,
    )

app = FastAPI(
    title="Razorpay buildathon- Lossfunction API",
    description="Cost-Optimized Two-Tier Fraud Risk Scorer with Defense-Only Security Boundary"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Two-tier gating band
# ---------------------------------------------------------------------------
TIER1_LOW = 0.20
TIER1_HIGH = 0.85
TRIAGE_PASS = "Fast-Path Pass"
TRIAGE_GRAY = "Deep Queue (Gray Area)"
TRIAGE_FLAG = "Fast-Path Flag"

# Persona -> MCC (mirrors data_pipeline.py)
PERSONA_MCC = {
    "digital_saas": "5734",
    "electronics": "5732",
    "quick_commerce": "5812",
    "gaming_assets": "7995",
}

# BIN regional risk (mirrors data_pipeline.py bins_data); unknown BIN -> default
BIN_REGIONAL_RISK = {
    "451123": 0.015, "400015": 0.025, "510022": 0.018, "411122": 0.020,
    "607100": 0.085, "504437": 0.065, "652156": 0.030,
}
DEFAULT_BIN_RISK = 0.03
INSTANT_LIQUID_PERSONAS = ("gaming_assets", "digital_saas")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
backend_dir = os.path.dirname(__file__)
data_dir = os.path.join(os.path.dirname(backend_dir), 'data')
predictions_path = os.path.join(data_dir, 'test_predictions.csv')
metadata_path = os.path.join(data_dir, 'model_metadata.json')
metrics_path = os.path.join(data_dir, 'metrics_summary.json')
shap_values_path = os.path.join(data_dir, 'test_shap_values.npy')
shap_indices_path = os.path.join(data_dir, 'test_shap_indices.npy')

tier1_model_path = os.path.join(data_dir, 'tier1_lightgbm.txt')
tier2_model_path = os.path.join(data_dir, 'tier2_xgboost.bin')
tier2_calibrator_platt_path = os.path.join(data_dir, 'tier2_calibrator_platt.pkl')
tier2_calibrator_isotonic_path = os.path.join(data_dir, 'tier2_calibrator_isotonic.pkl')
review_db_path = os.environ.get("REVIEW_DECISIONS_DB", os.path.join(data_dir, 'review_decisions.db'))

predictions_df = None
model_metadata = None
shap_values = None
shap_row_indices = None

tier1_booster = None
tier2_model = None
tier2_calibrator = None
tier2_calibration_method = "platt"


# ---------------------------------------------------------------------------
# Data + model loading
# ---------------------------------------------------------------------------
def load_data():
    global predictions_df, model_metadata, shap_values, shap_row_indices
    if os.path.exists(predictions_path):
        df = pd.read_csv(predictions_path)
        df['tx_id'] = [f"TXN_IN_{i:05d}" for i in range(len(df))]
        predictions_df = df
    else:
        print(f"Warning: {predictions_path} not found. Run model_pipeline.py first.")

    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            model_metadata = json.load(f)

    if os.path.exists(shap_values_path):
        shap_values = np.load(shap_values_path)
    if os.path.exists(shap_indices_path):
        shap_row_indices = np.load(shap_indices_path)


def load_models():
    """Load Tier-1 LightGBM booster, Tier-2 XGBoost model, and Tier-2 calibrator."""
    global tier1_booster, tier2_model, tier2_calibrator, tier2_calibration_method

    if os.path.exists(tier1_model_path):
        tier1_booster = lgb.Booster(model_file=tier1_model_path)
    else:
        print(f"Warning: Tier-1 model not found at {tier1_model_path}. Run model_pipeline.py first.")

    if os.path.exists(tier2_model_path):
        tier2_model = xgb.XGBClassifier()
        tier2_model.load_model(tier2_model_path)
    else:
        print(f"Warning: Tier-2 model not found at {tier2_model_path}. Run model_pipeline.py first.")

    calibration_method = "platt"
    if model_metadata and model_metadata.get("calibration"):
        calibration_method = model_metadata["calibration"].get("method", "platt")
    tier2_calibration_method = calibration_method

    cal_path = tier2_calibrator_isotonic_path if calibration_method == "isotonic" else tier2_calibrator_platt_path
    if os.path.exists(cal_path):
        with open(cal_path, 'rb') as f:
            tier2_calibrator = pickle.load(f)
    else:
        print(f"Warning: Tier-2 calibrator not found at {cal_path}. Using raw probabilities.")


@app.on_event("startup")
def on_startup():
    load_data()
    load_models()
    init_db(review_db_path)


# ---------------------------------------------------------------------------
# SQLite review store helpers
# ---------------------------------------------------------------------------
def _review_db() -> str:
    return review_db_path


def _get_review_status(tx_id: str) -> str:
    raw = get_decision(tx_id, path=_review_db())
    raw = normalize_decision(raw)
    if raw == "Allowed":
        return "Allowed"
    if raw == "Held":
        return "Held"
    return "Pending"


def _get_all_reviews() -> dict:
    return {k: normalize_decision(v) for k, v in get_all_decisions(path=_review_db()).items()}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ActionRequest(BaseModel):
    tx_id: str
    action: str  # "Allow" or "Hold"
    reviewer: str = "RiskOps_Analyst_01"


class LiveScoreRequest(BaseModel):
    amount: float
    merchant_persona: str = "digital_saas"
    # Card fields
    card_bin: str = "451123"
    billing_pincode: str = "400001"
    shipping_pincode: str = "400001"
    card_testing_velocity_60s: int = 0
    device_mismatch: int = 0
    ip_mismatch: int = 0
    hour_ist: int = 14
    velocity_1h: int = 1
    # Payment method — card | upi | netbanking
    payment_method: str = "card"
    # UPI-specific (optional, relevant when payment_method == "upi")
    vpa: Optional[str] = None
    upi_velocity_60s: int = 0
    vpa_age_days: int = 365
    # Net-Banking-specific (optional, relevant when payment_method == "netbanking")
    ifsc_code: Optional[str] = None
    netbanking_session_risk: float = 0.0
    # ---- Feature inputs for REAL Tier-1/Tier-2 inference (neutral defaults) ----
    mcc: Optional[str] = None                                   # merchant category; defaults from persona
    pincode_distance_risk: Optional[float] = None               # override; else derived from billing vs shipping
    amount_vs_historical_ratio: float = 1.0                     # past-only expanding ratio; 1.0 = no signal


# ---------------------------------------------------------------------------
# Two-tier decision logic
# ---------------------------------------------------------------------------
def assign_tier1_triage(score: float) -> str:
    if score < TIER1_LOW:
        return TRIAGE_PASS
    if score >= TIER1_HIGH:
        return TRIAGE_FLAG
    return TRIAGE_GRAY


def compute_optimal_threshold(amount: float, persona_id: str, personas_config: dict) -> float:
    cfg = personas_config[persona_id]
    m = cfg["margin"]
    is_dig = cfg["is_digital"]
    prod_loss = 0.0 if is_dig else amount
    cost_fn = prod_loss + cfg["C_chargeback_fee"] + cfg["C_penalty"]
    cost_fp = cfg["C_friction"] + cfg["C_churn"] + m * amount
    p_star = cost_fp / (cost_fn + cost_fp - cfg["C_review"])
    return float(np.clip(p_star, 0.01, 0.95))


def gated_decision(row) -> str:
    """Two-tier gated Hold/Allow decision honoring Tier-1 triage."""
    triage = row.get('tier1_triage') if hasattr(row, 'get') else None
    if triage == TRIAGE_PASS:
        return "Allow"      # Tier-1 auto-clear; Tier-2 never ran
    if triage == TRIAGE_FLAG:
        return "Hold"       # Tier-1 auto-flag; Tier-2 never ran
    prob = float(row['fraud_probability'])
    thresh = float(row['cost_optimal_threshold'])
    return "Hold" if prob > thresh else "Allow"


def _to_logits(p, eps=1e-6):
    clipped = float(np.clip(p, eps, 1.0 - eps))
    return np.log(clipped / (1.0 - clipped))


def apply_tier2_calibration(raw_prob: float) -> float:
    """Apply fitted calibrator to raw Tier-2 probability; fall back to raw if unavailable."""
    if tier2_calibrator is None:
        return float(np.clip(raw_prob, 0.0, 1.0))
    if tier2_calibration_method == "isotonic":
        out = tier2_calibrator.transform(np.array([raw_prob], dtype=float))[0]
        return float(np.clip(out, 0.0, 1.0))
    # Platt scaling on logit(raw)
    x = np.array([[_to_logits(raw_prob)]], dtype=float)
    return float(tier2_calibrator.predict_proba(x)[0, 1])


def _payment_method_risk(pm: str, bin_risk: float, upi_velocity_60s: int, vpa_age_days: int, netbanking_session_risk: float) -> float:
    if pm == 'card':
        return float(bin_risk)
    if pm == 'upi':
        vel_risk = min(upi_velocity_60s * 0.12, 0.60)
        age_risk = max(0.0, 1.0 - vpa_age_days / 365.0) * 0.35
        return round(min(vel_risk + age_risk, 0.95), 4)
    return float(netbanking_session_risk)


def build_feature_map(payload: LiveScoreRequest, persona: str) -> dict:
    """Construct the exact feature dict Tier-1/Tier-2 were trained on (neutral defaults)."""
    metadata = model_metadata or {}
    mcc_encoding = metadata.get('mcc_encoding', {})
    global_prior = float(metadata.get('global_prior', 0.0104))
    persona_mcc = metadata.get('persona_mcc', PERSONA_MCC)

    amount = float(payload.amount)
    hour = int(payload.hour_ist) % 24
    night = hour >= 2 and hour <= 5
    instant = persona in INSTANT_LIQUID_PERSONAS
    time_mcc_anomaly = int(night and instant)

    mcc = payload.mcc or persona_mcc.get(persona, PERSONA_MCC.get(persona))
    mcc_fraud_rate = float(mcc_encoding.get(str(mcc), global_prior)) if mcc is not None else global_prior

    card_bin = str(payload.card_bin) if payload.card_bin is not None else ""
    bin_risk = BIN_REGIONAL_RISK.get(card_bin, DEFAULT_BIN_RISK)

    pm = (payload.payment_method or "card").lower()
    payment_method_risk = _payment_method_risk(pm, bin_risk, payload.upi_velocity_60s, payload.vpa_age_days, payload.netbanking_session_risk)

    if payload.pincode_distance_risk is not None:
        pincode_distance_risk = float(payload.pincode_distance_risk)
    else:
        pincode_distance_risk = 0.05 if str(payload.billing_pincode) == str(payload.shipping_pincode) else 0.45

    return {
        'amount_scaled': amount,
        'amount_vs_historical_ratio': float(payload.amount_vs_historical_ratio),
        'pincode_distance_risk': pincode_distance_risk,
        'card_testing_velocity_60s': int(payload.card_testing_velocity_60s),
        'bin_regional_risk': float(bin_risk),
        'time_mcc_anomaly': time_mcc_anomaly,
        'device_mismatch': int(payload.device_mismatch),
        'ip_mismatch': int(payload.ip_mismatch),
        'velocity_1h': int(payload.velocity_1h),
        'hour_ist': hour,
        'mcc_fraud_rate': mcc_fraud_rate,
        'payment_method_risk': float(payment_method_risk),
        'upi_velocity_60s': int(payload.upi_velocity_60s),
        'vpa_age_days': int(payload.vpa_age_days),
        'netbanking_session_risk': float(payload.netbanking_session_risk),
    }


# ---------------------------------------------------------------------------
# Transactions queue
# ---------------------------------------------------------------------------
@app.get("/api/transactions")
def get_transactions(
    persona: Optional[str] = Query(None, description="Filter by merchant persona: digital_saas, electronics, quick_commerce, gaming_assets"),
    triage: Optional[str] = Query(None, description="Filter by Tier 1 triage: Fast-Path Pass, Deep Queue (Gray Area), Fast-Path Flag"),
    limit: int = 150
):
    global predictions_df
    if predictions_df is None:
        load_data()
        if predictions_df is None:
            raise HTTPException(status_code=500, detail="Transaction data not loaded. Train the model first.")

    df_filtered = predictions_df.copy()

    if persona and persona != "all":
        df_filtered = df_filtered[df_filtered['merchant_persona'] == persona]

    if triage and triage != "all":
        df_filtered = df_filtered[df_filtered['tier1_triage'] == triage]

    queue_df = df_filtered.sort_values(by='fraud_probability', ascending=False).head(limit)

    reviews = _get_all_reviews()
    records = []
    for _, row in queue_df.iterrows():
        tx_id = row['tx_id']
        raw_status = reviews.get(tx_id, "Pending")
        if raw_status in ["Allow", "Allowed"]:
            status = "Allowed"
        elif raw_status in ["Hold", "Held"]:
            status = "Held"
        else:
            status = "Pending"

        # Two-tier gated suggested action
        if gated_decision(row) == "Hold":
            suggested_action = "Hold"
        elif row['tier1_triage'] == TRIAGE_GRAY and float(row['fraud_probability']) > 0.5 * float(row['cost_optimal_threshold']):
            suggested_action = "Review"   # gray-routed, not quite reaching p*
        else:
            suggested_action = "Allow"

        records.append({
            "tx_id": tx_id,
            "time_elapsed": int(row['Time']),
            "amount": float(row['amount_scaled']),
            "customer_id": row['customer_id'],
            "merchant_persona": row['merchant_persona'],
            "merchant_name": row['merchant_name'],
            "mcc": str(row['mcc']),
            "mcc_name": row['mcc_name'],
            "card_bank": row['card_bank'],
            "card_bin": str(row['card_bin']),
            "bin_regional_tier": row['bin_regional_tier'],
            "billing_pincode": str(row['billing_pincode']),
            "shipping_pincode": str(row['shipping_pincode']),
            "pincode_distance_risk": float(row['pincode_distance_risk']),
            "card_testing_velocity_60s": int(row['card_testing_velocity_60s']),
            "state": row['state'],
            "device_mismatch": int(row['device_mismatch']),
            "ip_mismatch": int(row['ip_mismatch']),
            "velocity_1h": int(row['velocity_1h']),
            "hour_ist": int(row['hour_ist']),
            "time_mcc_anomaly": int(row['time_mcc_anomaly']),
            "amount_vs_historical_ratio": float(row['amount_vs_historical_ratio']),
            "payment_method": str(row.get('payment_method', 'card')),
            "vpa": str(row['vpa']) if pd.notna(row.get('vpa')) else None,
            "upi_velocity_60s": int(row.get('upi_velocity_60s', 0)),
            "vpa_age_days": int(row.get('vpa_age_days', 0)),
            "ifsc_code": str(row['ifsc_code']) if pd.notna(row.get('ifsc_code')) else None,
            "bank_account_hash": str(row['bank_account_hash']) if pd.notna(row.get('bank_account_hash')) else None,
            "netbanking_session_risk": float(row.get('netbanking_session_risk', 0.0)),
            "payment_method_risk": float(row.get('payment_method_risk', 0.0)),
            "tier1_score": float(row['tier1_score']),
            "tier1_triage": row['tier1_triage'],
            "tier2_routed": int(row.get('tier2_routed', 1 if row['tier1_triage'] == TRIAGE_GRAY else 0)),
            "tier2_probability": (float(row['tier2_probability']) if pd.notna(row.get('tier2_probability')) else None),
            "fraud_probability": float(row['fraud_probability']),
            "cost_optimal_threshold": float(row['cost_optimal_threshold']),
            "suggested_action": suggested_action,
            "status": status,
            "true_class": int(row['Class'])
        })

    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@app.get("/api/metrics")
def get_metrics(persona: Optional[str] = Query(None)):
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=500, detail="Metrics not found. Train the model first.")

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    global predictions_df, model_metadata
    if predictions_df is None or model_metadata is None:
        load_data()

    p_cfg = model_metadata["personas_config"]

    total_hitl_cost = 0.0
    total_allow_all_cost = 0.0

    df_eval = predictions_df
    if persona and persona in p_cfg:
        df_eval = predictions_df[predictions_df['merchant_persona'] == persona]

    reviews = _get_all_reviews()
    reviewed = 0
    if df_eval is not None:
        eval_ids = set(df_eval['tx_id'].values.tolist())
        for _, row in df_eval.iterrows():
            tx_id = row['tx_id']
            pid = row['merchant_persona']
            cfg = p_cfg[pid]
            is_fraud = int(row['Class'])
            amount = float(row['amount_scaled'])

            prod_loss = 0.0 if cfg["is_digital"] else amount
            fn_cost = prod_loss + cfg["C_chargeback_fee"] + cfg["C_penalty"]
            fp_cost = cfg["C_friction"] + cfg["C_churn"] + cfg["margin"] * amount

            total_allow_all_cost += fn_cost if is_fraud == 1 else 0.0

            raw_dec = reviews.get(tx_id, None)
            if raw_dec:
                decision = "Hold" if raw_dec in ["Hold", "Held"] else "Allow"
            else:
                decision = gated_decision(row)   # two-tier gated default decision
            if decision == "Hold":
                hitl_cost = cfg["C_review"] if is_fraud == 1 else fp_cost
            else:
                hitl_cost = fn_cost if is_fraud == 1 else 0.0
            total_hitl_cost += hitl_cost

        reviewed = sum(1 for k in reviews if k in eval_ids)

    metrics["active_hitl"] = {
        "reviewed_count": reviewed,
        "total_hitl_cost": float(total_hitl_cost),
        "total_allow_all_cost": float(total_allow_all_cost),
        "savings_vs_allow_all": float(total_allow_all_cost - total_hitl_cost)
    }
    metrics["review_store"] = {"backend": "sqlite", "db_path": _review_db(), "total_reviews": count_decisions(path=_review_db())}

    return metrics


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------
@app.get("/api/explain/{tx_id}")
def get_explanation(tx_id: str, persona: Optional[str] = Query(None)):
    global predictions_df, model_metadata, shap_values, shap_row_indices
    if predictions_df is None or model_metadata is None:
        load_data()
        if predictions_df is None or model_metadata is None:
            raise HTTPException(status_code=500, detail="Data or model metadata not loaded.")

    matches = predictions_df[predictions_df['tx_id'] == tx_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")

    idx = matches.index[0]
    row = predictions_df.loc[idx]

    features = model_metadata['tier2_features']
    triage = row['tier1_triage']
    tier2_routed = bool(int(row.get('tier2_routed', 1 if triage == TRIAGE_GRAY else 0)))

    shap_chart_data = []
    if shap_values is not None and tier2_routed:
        # SHAP is computed ONLY for gray-routed rows; remap original test index -> SHAP row
        shap_pos = None
        if shap_row_indices is not None:
            hit = np.where(shap_row_indices == idx)[0]
            if len(hit) > 0:
                shap_pos = int(hit[0])
        elif idx < len(shap_values):
            shap_pos = idx

        if shap_pos is not None and shap_pos < len(shap_values):
            row_shap = shap_values[shap_pos]
            for f_name, s_val in zip(features, row_shap):
                val = float(row[f_name]) if f_name in row else 0.0
                shap_chart_data.append({"feature": f_name, "value": val, "shap_value": float(s_val)})

    positive_contribs = sorted(
        [item for item in shap_chart_data if item["shap_value"] > 0],
        key=lambda x: x["shap_value"], reverse=True
    )

    reason_codes = []
    for item in positive_contribs:
        f = item["feature"]; v = item["value"]
        if f == "card_testing_velocity_60s" and v > 0:
            reason_codes.append(f"Card Testing Velocity: {int(v)} rapid authentication failures within 60s")
        elif f == "upi_velocity_60s" and v > 1:
            reason_codes.append(f"UPI High Velocity: {int(v)} UPI payment attempts within 60 seconds — possible account takeover")
        elif f == "netbanking_session_risk" and v > 0.5:
            reason_codes.append(f"Net-Banking Session Anomaly: Session risk score {v:.2f} — suspicious login or credential reuse detected")
        elif f == "payment_method_risk" and v > 0.4:
            reason_codes.append(f"Payment Method Risk Elevated: Composite method risk {v:.2f} — high-risk payment channel detected")
        elif f == "vpa_age_days" and v < 30:
            reason_codes.append(f"New UPI VPA: VPA account is only {int(v)} day(s) old — disposable VPA pattern detected")
        elif f == "pincode_distance_risk" and v > 0.5:
            reason_codes.append(f"Logistics Distance Anomaly: High risk delivery mismatch ({row['billing_pincode']} -> {row['shipping_pincode']})")
        elif f == "bin_regional_risk" and v > 0.05:
            reason_codes.append(f"Regional BIN Mismatch: Rural/Co-operative card ({row['card_bank']}) on high-ticket merchant")
        elif f == "time_mcc_anomaly" and v == 1:
            reason_codes.append(f"Time-Window Anomaly: High-ticket liquid asset purchased at {int(row['hour_ist'])}:30 AM IST")
        elif f == "amount_vs_historical_ratio" and v > 1.5:
            reason_codes.append(f"Amount Velocity Spike: {v:.1f}x higher than customer's past expanding baseline")
        elif f == "device_mismatch" and v == 1:
            reason_codes.append("New/Unrecognized Device Fingerprint hash detected")
        elif f == "ip_mismatch" and v == 1:
            home = row['home_state'] if 'home_state' in row else 'home'
            reason_codes.append(f"Geolocation Mismatch: Transaction from {row['state']} (Home: {home})")
        elif f == "amount_scaled":
            reason_codes.append(f"Elevated transaction ticket size (INR {v:,.2f})")
        if len(reason_codes) >= 3:
            break

    if not reason_codes:
        if not tier2_routed:
            reason_codes.append(f"Tier-1 {triage}: Tier-2 XGBoost not routed for this row")
        else:
            reason_codes.append("Low overall behavioral anomaly signals")

    amount = float(row['amount_scaled'])
    pid = persona if (persona and persona in model_metadata["personas_config"]) else row['merchant_persona']
    cfg = model_metadata["personas_config"][pid]

    prod_loss = 0.0 if cfg["is_digital"] else amount
    fn_cost = prod_loss + cfg["C_chargeback_fee"] + cfg["C_penalty"]
    fp_cost = cfg["C_friction"] + cfg["C_churn"] + cfg["margin"] * amount

    p = float(row['fraud_probability'])
    el_allow = p * fn_cost
    el_block = p * cfg["C_review"] + (1 - p) * fp_cost

    return {
        "tx_id": tx_id,
        "merchant_persona": pid,
        "persona_name": cfg["name"],
        "probability": p,
        "tier1_score": float(row['tier1_score']),
        "tier1_triage": triage,
        "tier2_routed": tier2_routed,
        "tier2_probability": (float(row['tier2_probability']) if pd.notna(row.get('tier2_probability')) else None),
        "decision": gated_decision(row),
        "threshold": float(row['cost_optimal_threshold']),
        "reason_codes": reason_codes,
        "shap_chart_data": shap_chart_data,
        "cost_analysis": {
            "amount": amount,
            "margin": cfg["margin"],
            "is_digital": cfg["is_digital"],
            "expected_loss_allow": float(el_allow),
            "expected_loss_block": float(el_block),
            "chargeback_risk_cost": float(fn_cost),
            "friction_churn_cost": float(fp_cost),
            "review_cost": cfg["C_review"]
        }
    }


# ---------------------------------------------------------------------------
# Human-in-the-Loop action (SQLite persistence)
# ---------------------------------------------------------------------------
@app.post("/api/action")
def take_action(request: ActionRequest):
    global predictions_df, model_metadata
    if predictions_df is None or model_metadata is None:
        load_data()

    tx_id = request.tx_id
    action = request.action

    if action not in ["Allow", "Hold"]:
        raise HTTPException(status_code=400, detail="Action must be 'Allow' or 'Hold'.")

    matches = predictions_df[predictions_df['tx_id'] == tx_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Transaction ID not found.")

    record = upsert_decision(tx_id, action, reviewer=request.reviewer, path=_review_db())
    row = matches.iloc[0]

    true_class = int(row['Class'])
    amount = float(row['amount_scaled'])
    pid = row['merchant_persona']
    cfg = model_metadata["personas_config"][pid]

    fp_cost = cfg["C_friction"] + cfg["C_churn"] + cfg["margin"] * amount
    prod_loss = 0.0 if cfg["is_digital"] else amount
    fn_cost = prod_loss + cfg["C_chargeback_fee"] + cfg["C_penalty"]

    if action == "Hold":
        if true_class == 1:
            msg = f"Fraud Blocked! Prevented chargeback loss of INR {fn_cost:,.2f} on {cfg['name']}."
        else:
            msg = f"False Positive. Customer friction incurred: INR {fp_cost:,.2f} (LTV risk)."
    else:
        if true_class == 1:
            msg = f"False Negative Alert! Merchant loses INR {fn_cost:,.2f} in chargeback & penalties."
        else:
            msg = f"Genuine Transaction Cleared safely! Saved INR {fp_cost:,.2f} friction cost."

    return {
        "tx_id": tx_id,
        "action": action,
        "decision": record["decision"],
        "reviewer": record["reviewer"],
        "true_class": true_class,
        "feedback_message": msg,
        "status": "Success",
        "persistence": "sqlite",
        "db_path": _review_db(),
    }


# ---------------------------------------------------------------------------
# Live TWO-TIER scoring endpoint — REAL inference (no stub)
# ---------------------------------------------------------------------------
@app.post("/api/score_live")
def score_live_transaction(payload: LiveScoreRequest):
    t_start = time.perf_counter()

    if tier1_booster is None or model_metadata is None:
        load_models()
        if model_metadata is None:
            load_data()
        if tier1_booster is None:
            raise HTTPException(status_code=503, detail="Tier-1 model not loaded. Run model_pipeline.py first.")

    metadata = model_metadata or {}
    personas_config = metadata.get("personas_config", {})
    persona = payload.merchant_persona if payload.merchant_persona in personas_config else "digital_saas"
    tier1_features = metadata.get("tier1_features", [])
    tier2_features = metadata.get("tier2_features", [])

    feature_map = build_feature_map(payload, persona)
    amount = float(payload.amount)

    # ---------------- Tier 1 (always runs) ----------------
    t1_start = time.perf_counter()
    x1 = np.array([[float(feature_map.get(f, 0.0)) for f in tier1_features]], dtype=float)
    tier1_score = float(tier1_booster.predict(x1)[0])
    t1_latency_ms = (time.perf_counter() - t1_start) * 1000.0

    triage = assign_tier1_triage(tier1_score)
    auto_clear = triage == TRIAGE_PASS
    auto_flag = triage == TRIAGE_FLAG
    gray = triage == TRIAGE_GRAY

    # Cost-optimal threshold for this transaction
    if personas_config:
        threshold = compute_optimal_threshold(amount, persona, personas_config)
    else:
        threshold = 0.50

    # ---------------- Tier 2 (ONLY gray-band rows) ----------------
    tier2_required = gray
    tier2_info = None
    final_probability = tier1_score
    if tier2_required:
        if tier2_model is None:
            raise HTTPException(status_code=503, detail="Tier-2 model not loaded. Run model_pipeline.py first.")
        t2_start = time.perf_counter()
        x2 = np.array([[float(feature_map.get(f, 0.0)) for f in tier2_features]], dtype=float)
        raw_p = float(tier2_model.predict_proba(x2)[0, 1])
        cal_p = apply_tier2_calibration(raw_p)
        t2_latency_ms = (time.perf_counter() - t2_start) * 1000.0
        final_probability = cal_p
        tier2_info = {
            "raw_probability": round(raw_p, 6),
            "calibrated_probability": round(cal_p, 6),
            "calibration_method": tier2_calibration_method,
            "calibrated": tier2_calibrator is not None,
            "cost_optimal_threshold": round(threshold, 6),
            "latency_ms": round(t2_latency_ms, 2),
            "sla_target_met": t2_latency_ms < 500.0,
            "features_used": tier2_features,
        }

    # ---------------- Final two-tier decision ----------------
    if auto_clear:
        decision = "Allow"          # Tier-1 auto-clears; fraud here counts as a miss in e2e recall
    elif auto_flag:
        decision = "Hold"           # Tier-1 auto-flags; Tier-2 not called
    else:
        decision = "Hold" if final_probability > threshold else "Allow"

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "tier1": {
            "score": round(tier1_score, 6),
            "triage": triage,
            "latency_ms": round(t1_latency_ms, 2),
            "sla_target_met": t1_latency_ms < 20.0,
        },
        "tier2_required": tier2_required,                    # TRUE only for gray-band rows
        "tier2_routed_to_xgboost": tier2_required,
        "tier2": tier2_info,
        "final": {
            "decision": decision,
            "probability": round(float(final_probability), 6),
            "cost_optimal_threshold": round(threshold, 6),
            "auto_cleared_by_tier1": auto_clear,
            "auto_flagged_by_tier1": auto_flag,
            "note": "End-to-end recall must count Tier-1 auto-cleared frauds as missed.",
        },
        "merchant_persona": persona,
        "total_latency_ms": round(total_latency_ms, 2),
    }


# Mount static files if frontend is built
dist_path = os.path.join(os.path.dirname(backend_dir), 'frontend', 'dist')
if os.path.exists(dist_path) and os.listdir(dist_path):
    app.mount("/", StaticFiles(directory=dist_path, html=True), name="static")
