"""MetroGuard AI - control-room dashboard for the compressor anomaly API.

Run:
    uvicorn main:app --reload          # terminal 1 (use your API file name)
    streamlit run streamlit_app.py     # terminal 2
"""
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# name: (label, unit, min, max, step) - slider ranges are for the UI only
ANALOG = {
    "TP2": ("TP2 pressure", "bar", -1.0, 12.0, 0.01),
    "TP3": ("TP3 pressure", "bar", 0.0, 12.0, 0.01),
    "H1": ("H1 pressure", "bar", -1.0, 12.0, 0.01),
    "DV_pressure": ("DV pressure", "bar", -1.0, 10.0, 0.01),
    "Reservoirs": ("Reservoirs", "bar", 0.0, 12.0, 0.01),
    "Oil_temperature": ("Oil temperature", "°C", 0.0, 120.0, 0.1),
    "Motor_current": ("Motor current", "A", 0.0, 12.0, 0.01),
    "pressure_diff": ("Pressure difference", "bar", -12.0, 12.0, 0.01),
    "temperature_change": ("Temperature change", "°C", -20.0, 20.0, 0.1),
}
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level"]
FEATURES = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
            "Motor_current"] + DIGITAL + ["pressure_diff", "temperature_change"]
LABELS = {**{k: v[0] for k, v in ANALOG.items()},
          **{k: k.replace("_", " ") for k in DIGITAL}}

# Made-up sample readings for trying the interface, not operating limits.
PRESETS = {
    "Idle": [-0.01, 9.36, 9.34, -0.02, 9.36, 53.6, 0.04, 1, 0, 1, 1, 0, 1, 1, 0.0, 0.0],
    "Loaded": [8.9, 8.7, -0.01, -0.02, 8.7, 68.0, 5.8, 0, 1, 1, 0, 0, 1, 1, 0.0, 0.2],
    "Stress": [2.0, 5.5, 1.0, 2.1, 5.4, 88.0, 8.5, 0, 1, 0, 0, 1, 0, 0, 3.5, 6.0],
}
GREEN, RED, AMBER, INK, MUTED, GRID = (
    "#3DBE8B", "#E5484D", "#F2B134", "#E8EEF2", "#8FA6B8", "#27404F")

st.set_page_config(page_title="MetroGuard AI", page_icon="🚦", layout="wide")
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp button, .stApp input {font-family:'Barlow',sans-serif;}
.stApp h1,.stApp h2,.stApp h3 {font-family:'Barlow Semi Condensed',sans-serif;}
.block-container {padding-top:3.2rem; max-width:1320px;}
.mast {border-bottom:3px solid #F2B134; padding-bottom:.7rem;}
.mast h1 {margin:0; padding:0; font-size:2.5rem; line-height:1.1;}
.mast p {margin:.2rem 0 0; color:#8FA6B8;}
.verdict {display:flex; gap:1.3rem; align-items:center; background:#172A38;
  border-radius:14px; padding:1.1rem 1.3rem; border:1px solid #27404F;}
.verdict h2 {margin:0; padding:0; font-size:2rem; line-height:1.1;}
.verdict p {margin:.3rem 0 0; color:#8FA6B8;}
.lamps {background:#071017; border-radius:40px; padding:9px; display:flex;
  flex-direction:column; gap:9px; border:2px solid #34505F;}
.lamp {width:34px; height:34px; border-radius:50%; background:#1B2A34;}
.lamp.red {background:#E5484D; box-shadow:0 0 22px 5px #E5484D88;}
.lamp.green {background:#3DBE8B; box-shadow:0 0 22px 5px #3DBE8B88;}
.lamp.amber {background:#F2B134; box-shadow:0 0 22px 5px #F2B13488;}
</style>
""")

ss = st.session_state
ss.setdefault("history", [])


def load_preset(name):
    for feature, value in zip(FEATURES, PRESETS[name]):
        ss[feature] = bool(value) if feature in DIGITAL else float(value)


for feature, value in zip(FEATURES, PRESETS["Idle"]):
    ss.setdefault(feature, bool(value) if feature in DIGITAL else float(value))
    ss[feature] = ss[feature]  # keep values when widgets are re-created


@st.cache_data(ttl=300, show_spinner=False, max_entries=5000)
def predict(url, values):
    payload = {f: int(v) if f in DIGITAL else float(v) for f, v in zip(FEATURES, values)}
    response = requests.post(f"{url}/predict", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Barlow, sans-serif", color=INK, size=13))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=MUTED)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def signal(colour, title, text):
    lamps = "".join(f'<div class="lamp {c if c == colour else ""}"></div>'
                    for c in ("red", "amber", "green"))
    st.html(f'<div class="verdict" role="status"><div class="lamps">{lamps}</div>'
            f'<div><h2>{title}</h2><p>{text}</p></div></div>')


def dial(score, colour):
    # score_samples is negative: show its size, so further right = more unusual
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=-score,
        number=dict(valueformat=".3f", font=dict(size=40)),
        title=dict(text="Unusualness (negated anomaly score)", font=dict(size=14, color=MUTED)),
        gauge=dict(axis=dict(range=[0.3, 0.8], tickcolor=MUTED),
                   bar=dict(color=colour, thickness=0.75), bgcolor="#172A38", borderwidth=0)))
    style(fig, 230).update_layout(margin=dict(l=35, r=35, t=45, b=5))
    show(fig)


def drivers(url, values, baseline, score):
    """Swap one signal at a time to its baseline value and re-score."""
    effects = {}
    for i, feature in enumerate(FEATURES):
        if float(values[i]) != float(baseline[i]):
            trial = list(values)
            trial[i] = baseline[i]
            effects[LABELS[feature]] = predict(url, tuple(trial))["anomaly_score"] - score
    return pd.Series(effects, dtype=float).sort_values()


def timeline(frame, x, height=300):
    fig = go.Figure(go.Scatter(x=frame[x], y=frame["anomaly_score"], mode="lines",
                               line=dict(color=MUTED, width=2), showlegend=False,
                               hoverinfo="skip"))
    for label, colour, symbol in (("Normal", GREEN, "circle"), ("Anomaly", RED, "diamond")):
        part = frame[frame["prediction"] == label]
        fig.add_scatter(x=part[x], y=part["anomaly_score"], mode="markers", name=label,
                        marker=dict(color=colour, size=9, symbol=symbol))
    style(fig, height).update_layout(legend=dict(orientation="h", y=1.12),
                                     yaxis_title="Anomaly score (lower is worse)")
    return fig


# ---------- Header and sidebar ----------
st.html('<div class="mast"><h1>MetroGuard AI</h1>'
        '<p>Compressor condition monitoring for railway air production units</p></div>')

with st.sidebar:
    st.header("Connection")
    api = st.text_input("API address", "http://127.0.0.1:8000").rstrip("/")
    try:
        health = requests.get(f"{api}/health", timeout=3)
        health.raise_for_status()
        online = bool(health.json().get("model_loaded"))
    except (requests.RequestException, ValueError):
        online = False
    if online:
        st.success("API online and model loaded", icon="✅")
    else:
        st.error("Can't reach the model. Start the API with uvicorn.", icon="⚠️")
    st.header("Sample readings")
    for name in PRESETS:
        st.button(name, on_click=load_preset, args=(name,), width="stretch")
    st.caption("Samples are invented for testing the interface.")

live, replay, history_tab = st.tabs(["Live monitor", "Replay a CSV", "Logged readings"])

# ---------- Live monitor ----------
with live:
    controls, readout = st.columns([1.1, 1], gap="large")

    with controls:
        st.subheader("Sensors")
        columns = st.columns(2, gap="medium")
        for i, (name, (label, unit, low, high, step)) in enumerate(ANALOG.items()):
            # widen the range if a value falls outside it
            columns[i % 2].slider(f"{label} ({unit})", min(low, ss[name]),
                                  max(high, ss[name]), step=step, key=name)
        st.subheader("Digital signals")
        columns = st.columns(3)
        for i, name in enumerate(DIGITAL):
            columns[i % 3].toggle(LABELS[name], key=name)

    values = tuple(ss[f] for f in FEATURES)
    with readout:
        result = None
        if online:
            try:
                result = predict(api, values)
            except (requests.RequestException, ValueError) as error:
                st.error(f"Scoring failed: {error}")
        if result is None:
            signal("amber", "No signal", "Start the API to score this reading.")
        else:
            bad, score = result["is_anomaly"], result["anomaly_score"]
            signal("red" if bad else "green",
                   "Anomaly detected" if bad else "Running normally",
                   "Inspect the compressor and check the signals below." if bad
                   else "This reading matches the patterns the model learned.")
            dial(score, RED if bad else GREEN)

            st.subheader("What moves this score")
            reference = st.selectbox("Compare with sample", list(PRESETS), index=0)
            try:
                effects = drivers(api, values, PRESETS[reference], score)
            except (requests.RequestException, ValueError) as error:
                effects = pd.Series(dtype=float)
                st.error(f"Comparison failed: {error}")
            top = effects[effects.abs() > 1e-6]
            top = top.reindex(top.abs().sort_values().index).tail(6)
            if top.empty:
                st.info("No single signal changes the score compared with this sample.")
            else:
                fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                                       marker_color=AMBER,
                                       hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
                style(fig, 60 + 34 * len(top))
                show(fig)
                st.caption("Score change if that one signal took the sample's value. "
                           "Right of zero means it is making the reading look more unusual. "
                           "This is a sensitivity check, not a diagnosis.")

            if st.button("Log this reading", type="primary", width="stretch"):
                ss.history.append({"time": datetime.now(),
                                   "prediction": result["prediction"],
                                   "anomaly_score": score,
                                   **dict(zip(FEATURES, values))})
                st.toast("Reading logged")

# ---------- Replay ----------
with replay:
    st.write("Upload sensor data to score it row by row, in file order.")
    template = pd.DataFrame(list(PRESETS.values()), columns=FEATURES)
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "template.csv", "text/csv")
    uploaded = st.file_uploader("Sensor CSV", type="csv")
    if uploaded:
        data = pd.read_csv(uploaded)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error(f"Add these columns and upload again: {', '.join(missing)}")
        else:
            clean = data[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
            if len(clean) < len(data):
                st.warning(f"Skipped {len(data) - len(clean)} incomplete rows.")
            if clean.empty:
                st.error("The file has no complete rows to score.")
            else:
                total = min(len(clean), 1000)
                delay = st.select_slider("Pause between rows (seconds)", [0.0, 0.05, 0.2, 0.5])
                if st.button(f"Score {total} rows", type="primary", disabled=not online):
                    rows = []
                    progress, stats, chart = st.progress(0.0), st.empty(), st.empty()
                    try:
                        for n, (index, row) in enumerate(clean.head(total).iterrows(), 1):
                            out = predict(api, tuple(row[FEATURES]))
                            rows.append({"row": index, **row.to_dict(),
                                         "prediction": out["prediction"],
                                         "anomaly_score": out["anomaly_score"]})
                            # redraw in steps so large files stay fast
                            if delay or n == total or n % 25 == 0:
                                frame = pd.DataFrame(rows)
                                found = int(frame["prediction"].eq("Anomaly").sum())
                                progress.progress(n / total)
                                stats.markdown(f"**{n}** rows scored, anomalies: **{found}** "
                                               f"({found / n:.1%})")
                                chart.plotly_chart(timeline(frame, "row"), width="stretch",
                                                   key=f"replay_{n}")
                                time.sleep(delay)
                    except (requests.RequestException, ValueError) as error:
                        st.error(f"Stopped after {len(rows)} rows: {error}")
                    ss.replay = (uploaded.file_id, pd.DataFrame(rows))
                    chart.empty()  # the saved chart below replaces the live one
                saved = ss.get("replay")
                if saved and saved[0] == uploaded.file_id and not saved[1].empty:
                    scored = saved[1]
                    show(timeline(scored, "row"))
                    st.subheader("Most unusual rows")
                    st.dataframe(scored.nsmallest(10, "anomaly_score"), hide_index=True,
                                 width="stretch")
                    st.download_button("Download scored CSV", scored.to_csv(index=False),
                                       "predictions.csv", "text/csv")

# ---------- History ----------
with history_tab:
    if not ss.history:
        st.info("Nothing logged yet. Press “Log this reading” on the Live monitor.")
    else:
        log = pd.DataFrame(ss.history)
        a, b, c = st.columns(3)
        a.metric("Readings", len(log))
        b.metric("Anomalies", int(log["prediction"].eq("Anomaly").sum()))
        c.metric("Lowest score", f"{log['anomaly_score'].min():.3f}")
        show(timeline(log, "time"))
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("Download log", log.to_csv(index=False), "log.csv", "text/csv")
        st.button("Clear log", on_click=ss.history.clear)
