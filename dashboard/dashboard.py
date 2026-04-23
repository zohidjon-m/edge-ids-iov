import os
import time
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

IDS_URL       = os.getenv("IDS_URL",       "http://edge-ids:5000")
SIMULATOR_URL = os.getenv("SIMULATOR_URL", "http://simulator:8000")

# ============================================================
# Colour palettes — one per dataset
# ============================================================

ATTACK_COLORS_C17 = {
    "BENIGN":      "#2ecc71",
    "DoS":         "#e74c3c",
    "PortScan":    "#e67e22",
    "BruteForce":  "#9b59b6",
    "WebAttack":   "#3498db",
    "Bot":         "#95a5a6",
    "Infiltration":"#34495e",
}

# NEW: CICIoV2024 colour palette
ATTACK_COLORS_C24 = {
    "Benign":            "#2ecc71",
    "DoS":               "#e74c3c",
    "Spoofing_GAS":      "#e67e22",
    "Spoofing_RPM":      "#9b59b6",
    "Spoofing_SPEED":    "#3498db",
    "Spoofing_STEERING": "#f39c12",
}

MODEL_OPTIONS = {
    "Random Forest": "rf",
    "Decision Tree": "dt",
    "Extra Trees":   "et",
    "XGBoost":       "xgb",
    "Stacking":      "stacking",
}

st.set_page_config(
    page_title="IoV Edge IDS",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# Session state — CICIDS2017 (original) + CICIoV2024 (NEW)
# ============================================================

if "predictions"         not in st.session_state:
    st.session_state.predictions = []
if "last_scenario_msg"   not in st.session_state:
    st.session_state.last_scenario_msg = ""
if "selected_model"      not in st.session_state:
    st.session_state.selected_model = "Random Forest"
# NEW: CICIoV2024 session state
if "predictions_iov"     not in st.session_state:
    st.session_state.predictions_iov = []
if "last_scenario_iov"   not in st.session_state:
    st.session_state.last_scenario_iov = ""
if "selected_model_iov"  not in st.session_state:
    st.session_state.selected_model_iov = "Random Forest"


# ============================================================
# API helpers — CICIDS2017 (original, unchanged)
# ============================================================

def fetch_metrics():
    try:
        r = requests.get(f"{IDS_URL}/metrics", timeout=2)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def fetch_models():
    try:
        r = requests.get(f"{IDS_URL}/models", timeout=2)
        r.raise_for_status()
        return r.json().get("models", [])
    except Exception:
        return []


def switch_model(key: str):
    try:
        requests.post(f"{IDS_URL}/model/switch", json={"model": key}, timeout=2)
    except Exception:
        pass


def trigger_scenario(scenario: str):
    try:
        r = requests.post(f"{SIMULATOR_URL}/run", json={"scenario": scenario}, timeout=2)
        r.raise_for_status()
        return True
    except Exception:
        return False


# ============================================================
# NEW: API helpers — CICIoV2024
# ============================================================

def fetch_metrics_iov():
    try:
        r = requests.get(f"{IDS_URL}/metrics/iov", timeout=2)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def fetch_models_iov():
    try:
        r = requests.get(f"{IDS_URL}/models/info", timeout=2)
        r.raise_for_status()
        return r.json().get("CICIOV2024", [])
    except Exception:
        return []


def switch_model_iov(key: str):
    try:
        requests.post(f"{IDS_URL}/model/switch/iov", json={"model": key}, timeout=2)
    except Exception:
        pass


def trigger_scenario_iov(scenario: str):
    try:
        r = requests.post(f"{SIMULATOR_URL}/run/iov", json={"scenario": scenario}, timeout=2)
        r.raise_for_status()
        return True
    except Exception:
        return False


def fetch_accuracy_iov():
    try:
        r = requests.get(f"{SIMULATOR_URL}/accuracy/iov", timeout=2)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


# ============================================================
# Shared helpers
# ============================================================

def _format_ts(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%H:%M:%S")
    except Exception:
        return ts


def _build_feed_df(preds: list, n: int = 20) -> pd.DataFrame:
    rows = []
    for p in preds[:n]:
        rows.append({
            "Time":        _format_ts(p["timestamp"]),
            "Label":       p["label"],
            "Confidence":  f"{p['confidence']:.2%}",
            "Threat":      "🔴 Yes" if p["is_threat"] else "🟢 No",
            "Latency (ms)":f"{p['latency_ms']:.2f}",
        })
    return pd.DataFrame(rows)


def _row_style(row):
    color = "#ffcccc" if "Yes" in row["Threat"] else "#ccffcc"
    return [f"background-color: {color}"] * len(row)


def _pie_chart(dist: dict, benign_count: int, colors: dict, height: int = 300):
    pie_data = {}
    benign_key = next((k for k in colors if "benign" in k.lower()), list(colors.keys())[0])
    pie_data[benign_key] = benign_count
    pie_data.update({k: v for k, v in dist.items() if v > 0})
    if sum(pie_data.values()) == 0:
        return None
    labels = list(pie_data.keys())
    values = list(pie_data.values())
    clrs   = [colors.get(l, "#bdc3c7") for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker_colors=clrs, hole=0.35, textinfo="label+percent",
    ))
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10),
                      showlegend=False, height=height)
    return fig


def _latency_chart(preds: list, height: int = 280):
    latencies = [p["latency_ms"] for p in preds[:50]][::-1]
    if not latencies:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=latencies, mode="lines+markers",
                             name="Latency", line=dict(color="#3498db")))
    fig.add_hline(y=10, line_dash="dash", line_color="red",
                  annotation_text="Edge target (10ms)")
    fig.update_layout(xaxis_title="Flow #", yaxis_title="ms",
                      margin=dict(t=20, b=30, l=40, r=10), height=height)
    return fig


def _threat_timeline(preds: list, height: int = 280):
    if not preds:
        return None
    now = time.time()
    buckets: dict = {}
    for p in preds:
        try:
            ts = datetime.fromisoformat(p["timestamp"]).replace(tzinfo=timezone.utc).timestamp()
        except Exception:
            continue
        w = int((now - ts) // 10)
        if w < 10:
            k = f"-{w*10}s"
            buckets[w] = buckets.get(w, {"window": k, "threats": 0, "benign": 0})
            if p["is_threat"]:
                buckets[w]["threats"] += 1
            else:
                buckets[w]["benign"] += 1
    if not buckets:
        return None
    rows = sorted(buckets.values(), key=lambda x: x["window"], reverse=True)
    df_tl = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_bar(x=df_tl["window"], y=df_tl["threats"],
                name="Threats", marker_color="#e74c3c")
    fig.add_bar(x=df_tl["window"], y=df_tl["benign"],
                name="Benign",  marker_color="#2ecc71")
    fig.update_layout(barmode="stack", xaxis_title="Time window",
                      yaxis_title="Flows",
                      margin=dict(t=20, b=30, l=40, r=10), height=height)
    return fig


# ============================================================
# Fetch data for this refresh cycle
# ============================================================

metrics     = fetch_metrics()
metrics_iov = fetch_metrics_iov()

if metrics is None and metrics_iov is None:
    st.warning("⏳ Connecting to edge node...")
    time.sleep(2)
    st.rerun()

# Merge CICIDS2017 recent predictions into session_state
if metrics:
    new_preds = metrics.get("recent_predictions", [])
    existing_ts = {p["timestamp"] for p in st.session_state.predictions}
    for p in new_preds:
        if p["timestamp"] not in existing_ts:
            st.session_state.predictions.insert(0, p)
    st.session_state.predictions = st.session_state.predictions[:200]

# NEW: Merge CICIoV2024 recent predictions into session_state
if metrics_iov:
    new_preds_iov = metrics_iov.get("recent_predictions", [])
    existing_ts_iov = {p["timestamp"] for p in st.session_state.predictions_iov}
    for p in new_preds_iov:
        if p["timestamp"] not in existing_ts_iov:
            st.session_state.predictions_iov.insert(0, p)
    st.session_state.predictions_iov = st.session_state.predictions_iov[:200]


# ============================================================
# Page header + combined top metrics
# ============================================================

st.markdown("## 🚗 IoV Edge IDS — Live Threat Monitor")
st.caption("Real-time intrusion detection at the edge node — Network + Vehicle CAN Bus")
st.divider()

# Combined top metrics: network (left 3) | vehicle (right 3) | status (1)
m = metrics     or {}
mi = metrics_iov or {}

col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
with col1:
    st.metric("🌐 Network Flows",   m.get("total_flows", 0))
with col2:
    st.metric("🌐 Network Threats", m.get("threat_count", 0))
with col3:
    st.metric("🌐 Avg Latency",     f"{m.get('avg_latency_ms', 0):.2f} ms")
with col4:
    st.metric("🚗 Vehicle Flows",   mi.get("total_flows", 0))
with col5:
    st.metric("🚗 Vehicle Threats", mi.get("threat_count", 0))
with col6:
    st.metric("🚗 Avg Latency",     f"{mi.get('avg_latency_ms', 0):.2f} ms")
with col7:
    st.metric("Edge Node", "🟢 Active")

st.divider()

# ============================================================
# Tabs — one per dataset
# ============================================================

tab1, tab2 = st.tabs(["🌐 Network IDS — CICIDS2017", "🚗 Vehicle IDS — CICIoV2024"])

# ============================================================
# TAB 1: CICIDS2017 — original content, unchanged
# ============================================================

with tab1:

    # Model switcher
    st.subheader("🤖 Model Selection")
    model_col, table_col = st.columns([1, 2])
    models_list = fetch_models()

    with model_col:
        chosen = st.selectbox(
            "Select active model",
            list(MODEL_OPTIONS.keys()),
            index=list(MODEL_OPTIONS.keys()).index(st.session_state.selected_model)
                  if st.session_state.selected_model in MODEL_OPTIONS else 0,
            key="c17_model_select",
        )
        if chosen != st.session_state.selected_model:
            st.session_state.selected_model = chosen
            switch_model(MODEL_OPTIONS[chosen])
            st.success(f"Switched to {chosen}")

    with table_col:
        if models_list:
            rows = []
            for mdl in models_list:
                rows.append({
                    "Model":    ("**" + mdl["name"] + " ✓**") if mdl["is_active"] else mdl["name"],
                    "Accuracy": f"{mdl['accuracy']:.4f}",
                    "F1-Macro": f"{mdl['f1_macro']:.2f}",
                    "Status":   "🟢 Active" if mdl["is_active"] else "⚪ Idle",
                })
            st.table(pd.DataFrame(rows))

    st.divider()

    # Scenario control
    st.subheader("🎮 Demo Scenario Control")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        if st.button("🟢 Normal Traffic", use_container_width=True, key="c17_normal"):
            ok = trigger_scenario("normal_traffic")
            st.session_state.last_scenario_msg = "✅ Normal traffic started" if ok else "❌ Simulator unreachable"
    with sc2:
        if st.button("🔴 DoS Attack", use_container_width=True, key="c17_dos"):
            ok = trigger_scenario("dos_attack")
            st.session_state.last_scenario_msg = "✅ DoS attack started" if ok else "❌ Simulator unreachable"
    with sc3:
        if st.button("🔴 Port Scan", use_container_width=True, key="c17_portscan"):
            ok = trigger_scenario("port_scan")
            st.session_state.last_scenario_msg = "✅ Port scan started" if ok else "❌ Simulator unreachable"
    with sc4:
        if st.button("🔴 Brute Force", use_container_width=True, key="c17_bruteforce"):
            ok = trigger_scenario("brute_force")
            st.session_state.last_scenario_msg = "✅ Brute force started" if ok else "❌ Simulator unreachable"
    if st.session_state.last_scenario_msg:
        st.info(st.session_state.last_scenario_msg)

    st.divider()

    # Live feed + pie chart
    feed_col, pie_col = st.columns([3, 2])
    with feed_col:
        st.subheader("📡 Live Traffic Feed")
        df_feed = _build_feed_df(st.session_state.predictions)
        if not df_feed.empty:
            st.dataframe(df_feed.style.apply(_row_style, axis=1),
                         use_container_width=True, hide_index=True)
        else:
            st.caption("Waiting for traffic data...")

    with pie_col:
        st.subheader("🥧 Attack Distribution")
        fig = _pie_chart(m.get("attack_distribution", {}),
                         m.get("benign_count", 0), ATTACK_COLORS_C17)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No data yet...")

    st.divider()

    # Latency + threat timeline
    lat_col, tl_col = st.columns(2)
    with lat_col:
        st.subheader("⏱ Inference Latency")
        fig = _latency_chart(st.session_state.predictions)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Collecting latency data...")

    with tl_col:
        st.subheader("📊 Threat Timeline")
        fig = _threat_timeline(st.session_state.predictions)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Collecting timeline data...")


# ============================================================
# NEW TAB 2: CICIoV2024 — Vehicle CAN Bus IDS
# ============================================================

with tab2:

    # Model switcher for CICIoV2024
    st.subheader("🤖 Model Selection — CICIoV2024")
    model_col2, table_col2 = st.columns([1, 2])
    models_list_iov = fetch_models_iov()

    with model_col2:
        chosen_iov = st.selectbox(
            "Select active model",
            list(MODEL_OPTIONS.keys()),
            index=list(MODEL_OPTIONS.keys()).index(st.session_state.selected_model_iov)
                  if st.session_state.selected_model_iov in MODEL_OPTIONS else 0,
            key="c24_model_select",
        )
        if chosen_iov != st.session_state.selected_model_iov:
            st.session_state.selected_model_iov = chosen_iov
            switch_model_iov(MODEL_OPTIONS[chosen_iov])
            st.success(f"Switched to {chosen_iov}")

    with table_col2:
        if models_list_iov:
            rows = []
            for mdl in models_list_iov:
                rows.append({
                    "Model":    ("**" + mdl["name"] + " ✓**") if mdl["is_active"] else mdl["name"],
                    "Accuracy": f"{mdl['accuracy']:.4f}",
                    "F1-Macro": f"{mdl['f1_macro']:.2f}",
                    "Status":   "🟢 Active" if mdl["is_active"] else "⚪ Idle",
                })
            st.table(pd.DataFrame(rows))

    # Accuracy vs ground truth
    acc_data = fetch_accuracy_iov()
    if acc_data and "accuracy" in acc_data and acc_data["accuracy"] is not None:
        a_col, _ = st.columns([1, 2])
        with a_col:
            st.metric("✅ Accuracy vs Ground Truth",
                      f"{acc_data['accuracy']:.2%}",
                      help=f"Evaluated on {acc_data.get('evaluated_rows', 0)} sampled rows "
                           f"from simulation_with_labels.csv")

    st.divider()

    # Scenario control for CICIoV2024
    st.subheader("🎮 Vehicle Attack Scenario Control")
    vc1, vc2, vc3, vc4, vc5, vc6 = st.columns(6)
    with vc1:
        if st.button("🟢 Normal CAN", use_container_width=True, key="c24_normal"):
            ok = trigger_scenario_iov("normal_can")
            st.session_state.last_scenario_iov = "✅ Normal CAN started" if ok else "❌ Simulator unreachable"
    with vc2:
        if st.button("🔴 DoS CAN", use_container_width=True, key="c24_dos"):
            ok = trigger_scenario_iov("dos_can")
            st.session_state.last_scenario_iov = "✅ DoS CAN started" if ok else "❌ Simulator unreachable"
    with vc3:
        if st.button("🔴 Spoof GAS", use_container_width=True, key="c24_gas"):
            ok = trigger_scenario_iov("spoofing_gas")
            st.session_state.last_scenario_iov = "✅ GAS spoofing started" if ok else "❌ Simulator unreachable"
    with vc4:
        if st.button("🔴 Spoof RPM", use_container_width=True, key="c24_rpm"):
            ok = trigger_scenario_iov("spoofing_rpm")
            st.session_state.last_scenario_iov = "✅ RPM spoofing started" if ok else "❌ Simulator unreachable"
    with vc5:
        if st.button("🔴 Spoof Speed", use_container_width=True, key="c24_speed"):
            ok = trigger_scenario_iov("spoofing_speed")
            st.session_state.last_scenario_iov = "✅ Speed spoofing started" if ok else "❌ Simulator unreachable"
    with vc6:
        if st.button("🔴 Spoof Steer", use_container_width=True, key="c24_steer"):
            ok = trigger_scenario_iov("spoofing_steering")
            st.session_state.last_scenario_iov = "✅ Steering spoofing started" if ok else "❌ Simulator unreachable"

    if st.session_state.last_scenario_iov:
        st.info(st.session_state.last_scenario_iov)

    st.divider()

    # Live feed + pie chart
    feed_col2, pie_col2 = st.columns([3, 2])
    with feed_col2:
        st.subheader("📡 Live CAN Bus Feed")
        df_feed_iov = _build_feed_df(st.session_state.predictions_iov)
        if not df_feed_iov.empty:
            st.dataframe(df_feed_iov.style.apply(_row_style, axis=1),
                         use_container_width=True, hide_index=True)
        else:
            st.caption("Waiting for CAN bus data...")

    with pie_col2:
        st.subheader("🥧 Attack Distribution")
        fig = _pie_chart(mi.get("attack_distribution", {}),
                         mi.get("benign_count", 0), ATTACK_COLORS_C24)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No data yet...")

    st.divider()

    # Latency + threat timeline
    lat_col2, tl_col2 = st.columns(2)
    with lat_col2:
        st.subheader("⏱ Inference Latency")
        fig = _latency_chart(st.session_state.predictions_iov)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Collecting latency data...")

    with tl_col2:
        st.subheader("📊 Threat Timeline")
        fig = _threat_timeline(st.session_state.predictions_iov)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Collecting timeline data...")

    # Confusion matrix (shown when accuracy evaluation completes)
    cm = acc_data.get("confusion_matrix", {}) if acc_data else {}
    if cm:
        st.divider()
        st.subheader("🔢 Confusion Matrix (sampled evaluation)")
        classes = sorted(cm.keys())
        matrix_rows = []
        for true_cls in classes:
            row = {"True \\ Pred": true_cls}
            for pred_cls in classes:
                row[pred_cls] = cm.get(true_cls, {}).get(pred_cls, 0)
            matrix_rows.append(row)
        st.dataframe(pd.DataFrame(matrix_rows).set_index("True \\ Pred"),
                     use_container_width=True)

# ============================================================
# Auto-refresh every 2 seconds (unchanged)
# ============================================================

time.sleep(2)
st.rerun()
