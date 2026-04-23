import os
import logging
import threading
import time
import random
from typing import Optional

import numpy as np
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

IDS_URL          = os.getenv("IDS_URL", "http://edge-ids:5000")
FLOWS_PER_SECOND = int(os.getenv("FLOWS_PER_SECOND", "5"))

# ============================================================
# CICIDS2017 — original constants (paths updated to subdirectory)
# ============================================================

DATA_PATH = "/app/data/CICIDS2017/sim_no_labels.csv"   # updated path

SCENARIOS = {
    "normal_traffic": "BENIGN",
    "dos_attack":     "DoS",
    "port_scan":      "PortScan",
    "brute_force":    "BruteForce",
}

# ============================================================
# NEW: CICIoV2024 constants
# ============================================================

_C24_DATA_PATH    = "/app/data/CICIOV2024/simulation_no_labels.csv"
_C24_LABELED_PATH = "/app/data/CICIOV2024/simulation_with_labels.csv"

SCENARIOS_IOV = {
    "normal_can":        "Benign",
    "dos_can":           "DoS",
    "spoofing_gas":      "Spoofing_GAS",
    "spoofing_rpm":      "Spoofing_RPM",
    "spoofing_speed":    "Spoofing_SPEED",
    "spoofing_steering": "Spoofing_STEERING",
}

app = FastAPI(title="IoV Traffic Simulator", version="2.0.0")

LABEL_COL = "Label"

# ============================================================
# CICIDS2017 global state — original, unchanged
# ============================================================

_df: Optional[pd.DataFrame] = None
_df_by_label: dict = {}
_feature_cols: list = []

_mode             = "free-run"
_current_scenario: Optional[str] = None
_scenario_event   = threading.Event()
_state_lock       = threading.Lock()

# ============================================================
# NEW: CICIoV2024 global state (mirrors CICIDS2017 pattern)
# ============================================================

_c24_df: Optional[pd.DataFrame] = None
_c24_df_by_label: dict = {}
_c24_feature_cols: list = []

_c24_mode             = "free-run"
_c24_current_scenario: Optional[str] = None
_c24_scenario_event   = threading.Event()
_c24_state_lock       = threading.Lock()

# NEW: accuracy evaluated by sampling labeled CSV and calling /predict/iov
_c24_accuracy_result: dict = {}
_c24_accuracy_lock = threading.Lock()


# ============================================================
# CICIDS2017 data loading — original, unchanged
# ============================================================

def _generate_synthetic(n: int = 1000) -> pd.DataFrame:
    log.warning("Data file not found — generating synthetic traffic data")
    rng = np.random.default_rng(42)
    cols = [f"feature_{i}" for i in range(78)]
    return pd.DataFrame(rng.uniform(0, 100, size=(n, 78)), columns=cols)


def load_data() -> pd.DataFrame:
    global _feature_cols, _df_by_label

    labeled_path = "/app/data/CICIDS2017/sim_with_labels.csv"   # updated path
    try:
        df_labeled = pd.read_csv(labeled_path)
        df_labeled.replace([np.inf, -np.inf], 0, inplace=True)
        df_labeled.fillna(0, inplace=True)
        feat_cols = [c for c in df_labeled.columns if c != LABEL_COL]
        _feature_cols = feat_cols
        for lbl, grp in df_labeled.groupby(LABEL_COL):
            _df_by_label[str(lbl)] = grp[feat_cols].reset_index(drop=True)
        log.info("CICIDS2017 scenario data: %d rows, %d classes", len(df_labeled), len(_df_by_label))
    except FileNotFoundError:
        log.warning("CICIDS2017 sim_with_labels.csv not found — scenarios will use random rows")

    try:
        df = pd.read_csv(DATA_PATH)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)
        if not _feature_cols:
            _feature_cols = [c for c in df.columns if c != LABEL_COL]
        log.info("CICIDS2017 free-run data: %d rows", len(df))
        return df[_feature_cols] if _feature_cols else df
    except FileNotFoundError:
        pass

    if _df_by_label:
        df = pd.concat(list(_df_by_label.values()), ignore_index=True)
        log.warning("CICIDS2017: using labeled data for free-run (no unlabeled file)")
        return df

    df = _generate_synthetic()
    _feature_cols = list(df.columns)
    return df


# ============================================================
# NEW: CICIoV2024 data loading
# ============================================================

def load_data_iov() -> pd.DataFrame:
    global _c24_feature_cols, _c24_df_by_label

    try:
        df_labeled = pd.read_csv(_C24_LABELED_PATH)
        df_labeled.replace([np.inf, -np.inf], 0, inplace=True)
        df_labeled.fillna(0, inplace=True)
        feat_cols = [c for c in df_labeled.columns if c != LABEL_COL]
        _c24_feature_cols = feat_cols
        for lbl, grp in df_labeled.groupby(LABEL_COL):
            _c24_df_by_label[str(lbl)] = grp[feat_cols].reset_index(drop=True)
        log.info("CICIoV2024 scenario data: %d rows, %d classes", len(df_labeled), len(_c24_df_by_label))
    except FileNotFoundError:
        log.warning("CICIoV2024 simulation_with_labels.csv not found — scenarios will use random rows")

    try:
        df = pd.read_csv(_C24_DATA_PATH)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)
        if not _c24_feature_cols:
            _c24_feature_cols = list(df.columns)
        log.info("CICIoV2024 free-run data: %d rows", len(df))
        return df[_c24_feature_cols] if _c24_feature_cols else df
    except FileNotFoundError:
        pass

    if _c24_df_by_label:
        df = pd.concat(list(_c24_df_by_label.values()), ignore_index=True)
        log.warning("CICIoV2024: using labeled data for free-run")
        return df

    log.error("CICIoV2024: no data files found")
    return pd.DataFrame()


# ============================================================
# CICIDS2017 send helpers — original, unchanged
# ============================================================

def _send_row(row: pd.Series):
    payload = {"features": row.to_dict()}
    try:
        requests.post(f"{IDS_URL}/predict", json=payload, timeout=3)
    except Exception as e:
        log.debug("CICIDS2017 send failed: %s", e)


def _rows_for_label(label: str, count: int) -> list:
    if label in _df_by_label and len(_df_by_label[label]) > 0:
        src = _df_by_label[label]
        return [src.iloc[random.randint(0, len(src) - 1)] for _ in range(count)]
    return [_df.iloc[random.randint(0, len(_df) - 1)] for _ in range(count)]


# ============================================================
# NEW: CICIoV2024 send helpers
# ============================================================

def _send_row_iov(row: pd.Series):
    payload = {"features": row.to_dict()}
    try:
        requests.post(f"{IDS_URL}/predict/iov", json=payload, timeout=3)
    except Exception as e:
        log.debug("CICIoV2024 send failed: %s", e)


def _rows_for_label_iov(label: str, count: int) -> list:
    if label in _c24_df_by_label and len(_c24_df_by_label[label]) > 0:
        src = _c24_df_by_label[label]
        return [src.iloc[random.randint(0, len(src) - 1)] for _ in range(count)]
    if _c24_df is not None and len(_c24_df) > 0:
        return [_c24_df.iloc[random.randint(0, len(_c24_df) - 1)] for _ in range(count)]
    return []


# ============================================================
# CICIDS2017 replay loop — original, unchanged
# ============================================================

def replay_loop():
    global _mode, _current_scenario
    interval = 1.0 / FLOWS_PER_SECOND
    indices = list(range(len(_df)))
    random.shuffle(indices)
    pos = 0

    while True:
        if _scenario_event.is_set():
            _scenario_event.clear()
            with _state_lock:
                scenario = _current_scenario
            label = SCENARIOS.get(scenario, "BENIGN")
            log.info("CICIDS2017 scenario: %s (%s), 40 rows", scenario, label)
            for row in _rows_for_label(label, 40):
                _send_row(row)
                time.sleep(interval)
            with _state_lock:
                _mode = "free-run"
                _current_scenario = None
            log.info("CICIDS2017 scenario complete, resuming free-run")
            continue

        if pos >= len(indices):
            random.shuffle(indices)
            pos = 0
        _send_row(_df.iloc[indices[pos]])
        pos += 1
        time.sleep(interval)


# ============================================================
# NEW: CICIoV2024 replay loop (same structure as CICIDS2017)
# ============================================================

def replay_loop_iov():
    global _c24_mode, _c24_current_scenario
    interval = 1.0 / FLOWS_PER_SECOND
    indices = list(range(len(_c24_df)))
    random.shuffle(indices)
    pos = 0

    while True:
        if _c24_scenario_event.is_set():
            _c24_scenario_event.clear()
            with _c24_state_lock:
                scenario = _c24_current_scenario
            label = SCENARIOS_IOV.get(scenario, "Benign")
            log.info("CICIoV2024 scenario: %s (%s), 40 rows", scenario, label)
            for row in _rows_for_label_iov(label, 40):
                _send_row_iov(row)
                time.sleep(interval)
            with _c24_state_lock:
                _c24_mode = "free-run"
                _c24_current_scenario = None
            log.info("CICIoV2024 scenario complete, resuming free-run")
            continue

        if pos >= len(indices):
            random.shuffle(indices)
            pos = 0
        _send_row_iov(_c24_df.iloc[indices[pos]])
        pos += 1
        time.sleep(interval)


# ============================================================
# NEW: CICIoV2024 accuracy evaluation (runs once at startup)
# ============================================================

def _evaluate_iov_accuracy():
    """Sample 500 rows from the labeled CSV, send to /predict/iov,
    compare against ground truth. Stores result in _c24_accuracy_result."""
    try:
        df = pd.read_csv(_C24_LABELED_PATH)
        sample = df.sample(n=min(500, len(df)), random_state=42)
        feat_cols = [c for c in sample.columns if c != LABEL_COL]
        correct, total = 0, 0
        conf_matrix: dict = {}
        for _, row in sample.iterrows():
            true_label = row[LABEL_COL]
            features = row[feat_cols].to_dict()
            try:
                r = requests.post(
                    f"{IDS_URL}/predict/iov",
                    json={"features": features},
                    timeout=3,
                )
                pred_label = r.json().get("label", "")
                if true_label not in conf_matrix:
                    conf_matrix[true_label] = {}
                conf_matrix[true_label][pred_label] = conf_matrix[true_label].get(pred_label, 0) + 1
                if pred_label == true_label:
                    correct += 1
                total += 1
            except Exception:
                pass

        accuracy = round(correct / total, 4) if total > 0 else None
        with _c24_accuracy_lock:
            _c24_accuracy_result["accuracy"]         = accuracy
            _c24_accuracy_result["confusion_matrix"] = conf_matrix
            _c24_accuracy_result["evaluated_rows"]   = total
        log.info("CICIoV2024 evaluation: accuracy=%.4f (%d rows)", accuracy or 0, total)
    except Exception as e:
        log.warning("CICIoV2024 evaluation failed: %s", e)


# ============================================================
# Schemas
# ============================================================

class ScenarioRequest(BaseModel):
    scenario: str


# ============================================================
# Startup — initialise both datasets
# ============================================================

@app.on_event("startup")
def startup():
    global _df, _c24_df

    # CICIDS2017 data
    _df = load_data()

    # NEW: CICIoV2024 data
    _c24_df = load_data_iov()

    # Wait for IDS service to be ready
    for attempt in range(30):
        try:
            r = requests.get(f"{IDS_URL}/health", timeout=2)
            if r.status_code == 200:
                log.info("IDS service ready")
                break
        except Exception:
            pass
        log.info("Waiting for IDS service... (%d/30)", attempt + 1)
        time.sleep(2)

    # Start CICIDS2017 replay thread
    threading.Thread(target=replay_loop, daemon=True).start()
    log.info("CICIDS2017 replay started at %d flows/s", FLOWS_PER_SECOND)

    # NEW: Start CICIoV2024 replay thread
    if _c24_df is not None and len(_c24_df) > 0:
        threading.Thread(target=replay_loop_iov, daemon=True).start()
        log.info("CICIoV2024 replay started at %d flows/s", FLOWS_PER_SECOND)
        # NEW: Background accuracy evaluation (non-blocking)
        threading.Thread(target=_evaluate_iov_accuracy, daemon=True).start()
    else:
        log.warning("CICIoV2024 replay NOT started — no data loaded")


# ============================================================
# CICIDS2017 endpoints — original, unchanged
# ============================================================

@app.post("/run")
def run_scenario(req: ScenarioRequest):
    global _mode, _current_scenario
    if req.scenario not in SCENARIOS:
        return {"status": "error", "detail": f"Unknown scenario: {req.scenario}"}
    with _state_lock:
        _mode = "scenario"
        _current_scenario = req.scenario
    _scenario_event.set()
    return {"status": "started", "scenario": req.scenario}


@app.get("/status")
def status():
    with _state_lock:
        c17_mode     = _mode
        c17_scenario = _current_scenario
    # NEW: include CICIoV2024 status
    with _c24_state_lock:
        c24_mode     = _c24_mode
        c24_scenario = _c24_current_scenario
    return {
        "CICIDS2017": {"mode": c17_mode, "scenario": c17_scenario},
        "CICIOV2024": {"mode": c24_mode, "scenario": c24_scenario},
    }


# ============================================================
# NEW: CICIoV2024 endpoints
# ============================================================

@app.post("/run/iov")
def run_scenario_iov(req: ScenarioRequest):
    """NEW: Trigger a CICIoV2024 vehicle attack scenario."""
    global _c24_mode, _c24_current_scenario
    if req.scenario not in SCENARIOS_IOV:
        return {"status": "error", "detail": f"Unknown IoV scenario: {req.scenario}"}
    with _c24_state_lock:
        _c24_mode = "scenario"
        _c24_current_scenario = req.scenario
    _c24_scenario_event.set()
    return {"status": "started", "scenario": req.scenario}


@app.get("/status/iov")
def status_iov():
    """NEW: CICIoV2024 simulator status."""
    with _c24_state_lock:
        return {"mode": _c24_mode, "scenario": _c24_current_scenario}


@app.get("/accuracy/iov")
def accuracy_iov():
    """NEW: CICIoV2024 accuracy vs ground truth (evaluated at startup)."""
    with _c24_accuracy_lock:
        return dict(_c24_accuracy_result) or {"status": "evaluation pending"}


if __name__ == "__main__":
    uvicorn.run("simulate:app", host="0.0.0.0", port=8000)
