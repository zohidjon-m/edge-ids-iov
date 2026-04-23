import time
import threading
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional

app = FastAPI(title="IoV Edge IDS", version="2.0.0")

# ============================================================
# CICIDS2017 (network traffic) — original code, paths updated
# ============================================================

MODEL_META = {
    "dt":       {"name": "Decision Tree",  "accuracy": 0.9955, "f1_macro": 0.98},
    "rf":       {"name": "Random Forest",  "accuracy": 0.9961, "f1_macro": 0.98},
    "et":       {"name": "Extra Trees",    "accuracy": 0.9958, "f1_macro": 0.98},
    "xgb":      {"name": "XGBoost",        "accuracy": 0.9931, "f1_macro": 0.98},
    "stacking": {"name": "Stacking",       "accuracy": 0.9955, "f1_macro": 0.98},
}

_STACK_BASE_KEYS = ["dt", "rf", "et", "xgb"]

_models: Dict[str, Any] = {}
_le = None
_scaler = None
_sel_features: list = []
_active_key: str = "rf"
_lock = threading.Lock()

_stats = {
    "total_flows": 0,
    "threat_count": 0,
    "benign_count": 0,
    "latency_sum": 0.0,
    "attack_distribution": {
        "DoS": 0, "PortScan": 0, "BruteForce": 0,
        "WebAttack": 0, "Bot": 0, "Infiltration": 0,
    },
    "recent_predictions": deque(maxlen=50),
}

# ============================================================
# CICIoV2024 (vehicle CAN bus) — NEW
# ============================================================

# All 9 raw CAN columns in the order the scaler was fitted on (CSV column order)
_C24_ALL_COLS = [
    'ID', 'DATA_0', 'DATA_1', 'DATA_2', 'DATA_3',
    'DATA_4', 'DATA_5', 'DATA_6', 'DATA_7'
]

# NEW: CICIoV2024 model metadata
_C24_MODEL_META = {
    "dt":       {"name": "Decision Tree",  "accuracy": 1.00, "f1_macro": 1.00},
    "rf":       {"name": "Random Forest",  "accuracy": 1.00, "f1_macro": 1.00},
    "et":       {"name": "Extra Trees",    "accuracy": 1.00, "f1_macro": 1.00},
    "xgb":      {"name": "XGBoost",        "accuracy": 1.00, "f1_macro": 1.00},
    "stacking": {"name": "Stacking",       "accuracy": 1.00, "f1_macro": 1.00},
}

_C24_STACK_BASE_KEYS = ["dt", "rf", "et", "xgb"]  # same order as training

# NEW: CICIoV2024 runtime state (mirrors CICIDS2017 pattern)
_c24_models: Dict[str, Any] = {}
_c24_le = None
_c24_scaler = None
_c24_feature_indices: list = []
_c24_active_key: str = "rf"
_c24_lock = threading.Lock()

_c24_stats = {
    "total_flows": 0,
    "threat_count": 0,
    "benign_count": 0,
    "latency_sum": 0.0,
    "attack_distribution": {
        "DoS": 0, "Spoofing_GAS": 0, "Spoofing_RPM": 0,
        "Spoofing_SPEED": 0, "Spoofing_STEERING": 0,
    },
    "recent_predictions": deque(maxlen=50),
    "accuracy": None,        # precomputed at startup from X_sim_preprocessed.pkl
    "confusion_matrix": {},  # precomputed at startup
}


# ============================================================
# Schemas
# ============================================================

class PredictRequest(BaseModel):
    features: Dict[str, Any]

class SwitchRequest(BaseModel):
    model: str


# ============================================================
# Startup — load both model sets
# ============================================================

@app.on_event("startup")
def load_models():
    global _le, _scaler, _sel_features, _active_key
    global _c24_le, _c24_scaler, _c24_feature_indices, _c24_active_key

    # --- CICIDS2017 models (paths updated to CICIDS2017/ subdirectory) ---
    c17_base = "/app/trained_models/CICIDS2017"
    files_c17 = {
        "dt":       f"{c17_base}/dt_fs.pkl",
        "rf":       f"{c17_base}/rf_fs.pkl",
        "et":       f"{c17_base}/et_fs.pkl",
        "xgb":      f"{c17_base}/xgb_fs.pkl",
        "stacking": f"{c17_base}/stacking_fs.pkl",
    }
    for k, path in files_c17.items():
        _models[k] = joblib.load(path)
    _le           = joblib.load(f"{c17_base}/label_encoder.pkl")
    _scaler       = joblib.load(f"{c17_base}/scaler.pkl")
    _sel_features = joblib.load(f"{c17_base}/selected_features.pkl")
    _active_key   = "rf"

    # NEW: CICIoV2024 models
    c24_base = "/app/trained_models/CICIOV2024"
    files_c24 = {
        "dt":       f"{c24_base}/dt_fs.pkl",
        "rf":       f"{c24_base}/rf_fs.pkl",
        "et":       f"{c24_base}/et_fs.pkl",
        "xgb":      f"{c24_base}/xgb_fs.pkl",
        "stacking": f"{c24_base}/stacking_fs.pkl",
    }
    for k, path in files_c24.items():
        _c24_models[k] = joblib.load(path)
    _c24_le             = joblib.load(f"{c24_base}/label_encoder.pkl")
    _c24_scaler         = joblib.load(f"{c24_base}/scaler.pkl")
    _c24_feature_indices = joblib.load(f"{c24_base}/feature_indices.pkl")
    _c24_active_key     = "rf"

    # NEW: Precompute CICIoV2024 accuracy from preprocessed eval data
    _precompute_c24_accuracy()


def _precompute_c24_accuracy():
    """NEW: Run all preprocessed CICIoV2024 eval rows through the RF model
    and store accuracy + confusion matrix in _c24_stats."""
    try:
        import pandas as pd
        X = joblib.load("/app/data/CICIOV2024/X_sim_preprocessed.pkl")
        y_true = pd.read_csv(
            "/app/data/CICIOV2024/simulation_with_labels.csv"
        )["Label"].values

        preds = _c24_le.inverse_transform(
            _c24_models["rf"].predict(X)
        )
        accuracy = float((preds == y_true).mean())

        # Build confusion matrix as dict-of-dicts
        classes = list(_c24_le.classes_)
        cm = {c: {c2: 0 for c2 in classes} for c in classes}
        for true, pred in zip(y_true, preds):
            cm[true][pred] += 1

        with _c24_lock:
            _c24_stats["accuracy"] = round(accuracy, 4)
            _c24_stats["confusion_matrix"] = cm
    except Exception as e:
        # Non-fatal: data file may not be mounted
        print(f"[WARN] CICIoV2024 accuracy precomputation skipped: {e}")


# ============================================================
# CICIDS2017 helpers — original, unchanged
# ============================================================

def _build_input(features: Dict[str, Any]) -> np.ndarray:
    """CICIDS2017: extract 44 named features → scale → nan_to_num."""
    row = [float(features.get(f, 0)) for f in _sel_features]
    arr = np.array([row], dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = _scaler.transform(arr)
    return arr


def _run_model(key: str, arr: np.ndarray):
    """CICIDS2017: run base model or stacking ensemble."""
    if key == "stacking":
        base_preds = np.array(
            [[int(_models[k].predict(arr)[0]) for k in _STACK_BASE_KEYS]],
            dtype=np.float64,
        )
        proba = _models["stacking"].predict_proba(base_preds)[0]
    else:
        proba = _models[key].predict_proba(arr)[0]
    pred = int(np.argmax(proba))
    return pred, proba


def _record(label: str, confidence: float, is_threat: bool, latency_ms: float):
    """CICIDS2017: thread-safe stats update."""
    with _lock:
        _stats["total_flows"] += 1
        _stats["latency_sum"] += latency_ms
        if is_threat:
            _stats["threat_count"] += 1
            if label in _stats["attack_distribution"]:
                _stats["attack_distribution"][label] += 1
        else:
            _stats["benign_count"] += 1
        _stats["recent_predictions"].appendleft({
            "timestamp": datetime.utcnow().isoformat(),
            "label": label,
            "confidence": round(confidence, 4),
            "is_threat": is_threat,
            "latency_ms": round(latency_ms, 3),
        })


# ============================================================
# NEW: CICIoV2024 helpers
# ============================================================

def _build_input_c24(features: Dict[str, Any]) -> np.ndarray:
    """CICIoV2024 inference pipeline (per spec):
    Step 1: all 9 raw CAN values in column order
    Step 2: scaler.transform()   — NEVER fit_transform
    Step 3: nan_to_num
    Step 4: [:, feature_indices] — select 7 features by position
    """
    row = [float(features.get(f, 0)) for f in _C24_ALL_COLS]   # Step 1
    arr = np.array([row], dtype=np.float64)
    arr = _c24_scaler.transform(arr)                             # Step 2
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)  # Step 3
    arr = arr[:, _c24_feature_indices]                           # Step 4
    return arr


def _run_model_c24(key: str, arr: np.ndarray):
    """CICIoV2024: run base model or stacking ensemble.
    Steps 5-7: predict base models → stack → stacking predict."""
    if key == "stacking":
        # Step 5+6: collect base predictions in training order
        base_preds = np.array(
            [[int(_c24_models[k].predict(arr)[0]) for k in _C24_STACK_BASE_KEYS]],
            dtype=np.float64,
        )
        # Step 7: meta-learner prediction
        proba = _c24_models["stacking"].predict_proba(base_preds)[0]
    else:
        proba = _c24_models[key].predict_proba(arr)[0]
    pred = int(np.argmax(proba))
    return pred, proba


def _record_c24(label: str, confidence: float, is_threat: bool, latency_ms: float):
    """CICIoV2024: thread-safe stats update."""
    with _c24_lock:
        _c24_stats["total_flows"] += 1
        _c24_stats["latency_sum"] += latency_ms
        if is_threat:
            _c24_stats["threat_count"] += 1
            if label in _c24_stats["attack_distribution"]:
                _c24_stats["attack_distribution"][label] += 1
        else:
            _c24_stats["benign_count"] += 1
        _c24_stats["recent_predictions"].appendleft({
            "timestamp": datetime.utcnow().isoformat(),
            "label": label,
            "confidence": round(confidence, 4),
            "is_threat": is_threat,
            "latency_ms": round(latency_ms, 3),
        })


# ============================================================
# CICIDS2017 endpoints — original, unchanged
# ============================================================

@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    arr = _build_input(req.features)
    with _lock:
        key = _active_key
    pred, proba = _run_model(key, arr)
    confidence = float(proba.max())
    label = _le.inverse_transform([pred])[0]
    is_threat = label != "BENIGN"
    latency_ms = (time.perf_counter() - t0) * 1000
    _record(label, confidence, is_threat, latency_ms)
    return {
        "prediction": pred,
        "label": label,
        "confidence": round(confidence, 4),
        "is_threat": is_threat,
        "latency_ms": round(latency_ms, 3),
        "model_used": MODEL_META[key]["name"],
    }


@app.post("/model/switch")
def switch_model(req: SwitchRequest):
    global _active_key
    if req.model not in _models:
        raise HTTPException(status_code=400, detail=f"Unknown model key: {req.model}")
    with _lock:
        _active_key = req.model
    return {"status": "ok", "active_model": MODEL_META[_active_key]["name"]}


@app.get("/models")
def list_models():
    with _lock:
        active = _active_key
    return {
        "models": [
            {
                "name": meta["name"],
                "key": key,
                "accuracy": meta["accuracy"],
                "f1_macro": meta["f1_macro"],
                "is_active": key == active,
            }
            for key, meta in MODEL_META.items()
        ]
    }


@app.get("/metrics")
def metrics():
    with _lock:
        total    = _stats["total_flows"]
        threat   = _stats["threat_count"]
        benign   = _stats["benign_count"]
        lat_sum  = _stats["latency_sum"]
        dist     = dict(_stats["attack_distribution"])
        recent   = list(_stats["recent_predictions"])
    avg_lat = round(lat_sum / total, 3) if total > 0 else 0.0
    return {
        "total_flows": total,
        "threat_count": threat,
        "benign_count": benign,
        "avg_latency_ms": avg_lat,
        "attack_distribution": dist,
        "recent_predictions": recent,
    }


# ============================================================
# NEW: CICIoV2024 endpoints
# ============================================================

@app.post("/predict/iov")
def predict_iov(req: PredictRequest):
    """CICIoV2024 vehicle CAN bus prediction."""
    t0 = time.perf_counter()
    arr = _build_input_c24(req.features)
    with _c24_lock:
        key = _c24_active_key
    pred, proba = _run_model_c24(key, arr)
    confidence = float(proba.max())
    label = _c24_le.inverse_transform([pred])[0]
    is_threat = label != "Benign"   # note: CICIoV2024 uses "Benign" not "BENIGN"
    latency_ms = (time.perf_counter() - t0) * 1000
    _record_c24(label, confidence, is_threat, latency_ms)
    return {
        "prediction": pred,
        "label": label,
        "confidence": round(confidence, 4),
        "is_threat": is_threat,
        "latency_ms": round(latency_ms, 3),
        "model_used": _C24_MODEL_META[key]["name"],
    }


@app.post("/predict/auto")
def predict_auto(req: PredictRequest):
    """Auto-detect dataset by feature names and route to correct model.
    CAN bus frames have 'ID' and 'DATA_0' keys → CICIoV2024.
    All other feature sets → CICIDS2017.
    """
    keys = set(req.features.keys())
    if "ID" in keys and "DATA_0" in keys:
        return predict_iov(req)
    return predict(req)


@app.post("/model/switch/iov")
def switch_model_iov(req: SwitchRequest):
    """NEW: Switch the active CICIoV2024 model."""
    global _c24_active_key
    if req.model not in _c24_models:
        raise HTTPException(status_code=400, detail=f"Unknown model key: {req.model}")
    with _c24_lock:
        _c24_active_key = req.model
    return {"status": "ok", "active_model": _C24_MODEL_META[_c24_active_key]["name"]}


@app.get("/metrics/iov")
def metrics_iov():
    """NEW: CICIoV2024 running stats + precomputed accuracy."""
    with _c24_lock:
        total   = _c24_stats["total_flows"]
        threat  = _c24_stats["threat_count"]
        benign  = _c24_stats["benign_count"]
        lat_sum = _c24_stats["latency_sum"]
        dist    = dict(_c24_stats["attack_distribution"])
        recent  = list(_c24_stats["recent_predictions"])
        acc     = _c24_stats["accuracy"]
        cm      = dict(_c24_stats["confusion_matrix"])
    avg_lat = round(lat_sum / total, 3) if total > 0 else 0.0
    return {
        "total_flows": total,
        "threat_count": threat,
        "benign_count": benign,
        "avg_latency_ms": avg_lat,
        "attack_distribution": dist,
        "recent_predictions": recent,
        "accuracy": acc,
        "confusion_matrix": cm,
    }


@app.get("/models/info")
def models_info():
    """NEW: Model info for both datasets."""
    with _lock:
        active_c17 = _active_key
    with _c24_lock:
        active_c24 = _c24_active_key
    return {
        "CICIDS2017": [
            {
                "name": meta["name"], "key": key,
                "accuracy": meta["accuracy"], "f1_macro": meta["f1_macro"],
                "is_active": key == active_c17,
            }
            for key, meta in MODEL_META.items()
        ],
        "CICIOV2024": [
            {
                "name": meta["name"], "key": key,
                "accuracy": meta["accuracy"], "f1_macro": meta["f1_macro"],
                "is_active": key == active_c24,
            }
            for key, meta in _C24_MODEL_META.items()
        ],
    }


@app.get("/health")
def health():
    """Updated: reports status of both model sets."""
    with _lock:
        active_c17 = _active_key
    with _c24_lock:
        active_c24 = _c24_active_key
    return {
        "status": "ok",
        "CICIDS2017": {
            "active_model": MODEL_META[active_c17]["name"],
            "models_loaded": len(_models),
        },
        # NEW:
        "CICIOV2024": {
            "active_model": _C24_MODEL_META[active_c24]["name"],
            "models_loaded": len(_c24_models),
        },
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=5000)
