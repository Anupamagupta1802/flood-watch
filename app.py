"""Fraser Valley River Watch: Gradio dashboard (runs on Hugging Face Spaces).

It never calls the APIs itself. It reads the ONE database that the GitHub
Action refreshes every hour (data/flood.db in the GitHub repo), and re-reads
it every 5 minutes, so the page updates on its own.

Run locally:  python app.py   then open http://localhost:7860
"""
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests

from stations import ACT_RISE, HORIZON_H, STATIONS, WATCH_RISE

# Where the database lives. On Hugging Face, set DATA_URL in the Space's
# Settings -> Variables, or edit the default below to your GitHub user name.
DATA_URL = os.environ.get(
    "DATA_URL",
    "https://raw.githubusercontent.com/YOUR-GITHUB-NAME/flood-watch/main/data/flood.db")
LOCAL_DB = Path(__file__).parent / "data" / "flood.db"
CACHE = Path(tempfile.gettempdir()) / "flood.db"
REFRESH_S = 300
LOCAL_TZ = "America/Vancouver"

ACTUAL, PRED, RAW, BASE, GLOFAS, RAIN = "#1f5fa8", "#e8740c", "#b9b9b9", "#8a8a8a", "#2e9e6b", "#5b8fd1"
NAMES = {sid: s["name"] for sid, s in STATIONS.items()}


# ------------------------------------------------------------------ data
def db_path():
    """Use the local file if present (testing); otherwise download from GitHub (cached 5 min)."""
    if LOCAL_DB.exists() and "YOUR-GITHUB-NAME" in DATA_URL:
        return LOCAL_DB
    if not CACHE.exists() or time.time() - CACHE.stat().st_mtime > REFRESH_S:
        r = requests.get(DATA_URL, timeout=30)
        r.raise_for_status()
        CACHE.write_bytes(r.content)
    return CACHE


def load():
    with sqlite3.connect(db_path()) as con:
        t = {name: pd.read_sql(f"SELECT * FROM {name}", con) for name in
             ["river_obs", "weather", "glofas", "predictions", "model_runs", "pipeline_runs"]}
    for name, cols in {"river_obs": ["ts"], "weather": ["ts"], "glofas": ["day"],
                       "predictions": ["made_at", "target_ts"], "pipeline_runs": ["run_at"]}.items():
        for c in cols:
            t[name][c] = pd.to_datetime(t[name][c]).dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)
    p = t["predictions"].merge(
        t["river_obs"][["station", "ts", "discharge"]].rename(
            columns={"ts": "target_ts", "discharge": "actual"}), on=["station", "target_ts"], how="left")
    for col, name in [("predicted", "err_model"), ("predicted_raw", "err_raw"), ("current", "err_base")]:
        p[name] = (p[col] - p["actual"]).abs() / p["actual"] * 100     # % error
    t["predictions"] = p
    return t


def status_of(change):
    if change >= ACT_RISE:
        return "🔴 Act now", "Pre-position sandbags and crews; patrol dikes; prepare public warnings"
    if change >= WATCH_RISE:
        return "🟠 Watch", "Inspect culverts and debris screens; brief on-call crews; check BC River Forecast Centre"
    return "🟢 Normal", "Routine monitoring"


# --------------------------------------------------------------- outputs
def overview(t):
    live = t["predictions"][t["predictions"]["source"] == "live"]
    rows = []
    for sid in STATIONS:
        s = live[live["station"] == sid].sort_values("made_at")
        if s.empty:
            continue
        last = s.iloc[-1]
        change = last["predicted"] / last["current"] - 1
        status, action = status_of(change)
        checked = t["predictions"][(t["predictions"]["station"] == sid)].dropna(subset=["actual"])
        recent = checked.sort_values("target_ts").tail(24)        # last 24 checked predictions
        rows.append({"River": NAMES[sid],
                     "Flow now (m³/s)": round(last["current"], 1),
                     f"Predicted in {HORIZON_H} h": round(last["predicted"], 1),
                     "Change": f"{change:+.0%}",
                     "Status": status,
                     "Suggested action": action,
                     "Model error, last 24 h": "—" if recent.empty else f"{recent['err_model'].mean():.1f}%",
                     "_sort": change})
    df = pd.DataFrame(rows)
    return df.sort_values("_sort", ascending=False).drop(columns="_sort") if len(df) else df


def headline(t):
    runs = t["pipeline_runs"].sort_values("run_at")
    obs = t["river_obs"]["ts"].max()
    last_run = runs["run_at"].iloc[-1] if len(runs) else None
    mins = int((pd.Timestamp.now(tz=LOCAL_TZ) - last_run).total_seconds() // 60) if last_run is not None else None
    ov = overview(t)
    n_act = ov["Status"].str.contains("Act").sum() if len(ov) else 0
    n_watch = ov["Status"].str.contains("Watch").sum() if len(ov) else 0
    if n_act:
        msg = f"**{n_act} river(s) rising fast. Consider acting now.**"
    elif n_watch:
        msg = f"**{n_watch} river(s) rising. Watch closely over the next {HORIZON_H} hours.**"
    else:
        msg = f"**All {len(ov)} rivers steady or falling over the next {HORIZON_H} hours.**"
    v = t["model_runs"]["version"].max()
    n = t["model_runs"].loc[t["model_runs"]["version"].idxmax(), "n_train"] if len(t["model_runs"]) else 0
    return (f"{msg}\n\nLatest river reading: {obs:%a %d %b, %H:%M} (Pacific) · "
            f"pipeline last ran {mins} min ago · model v{v}, trained on {n:,} river-hours of data")


def flow_chart(t, sid, days, show_raw, show_glofas):
    since = pd.Timestamp.now(tz=LOCAL_TZ) - pd.Timedelta(days=days)
    obs = t["river_obs"][(t["river_obs"]["station"] == sid) & (t["river_obs"]["ts"] >= since)]
    p = t["predictions"][(t["predictions"]["station"] == sid) & (t["predictions"]["target_ts"] >= since)]
    fig = go.Figure()
    fig.add_scatter(x=obs["ts"], y=obs["discharge"], name="Actual flow", mode="lines",
                    line=dict(color=ACTUAL, width=2.5))
    if show_raw:
        fig.add_scatter(x=p["target_ts"], y=p["predicted_raw"], name="Model before self-correction",
                        mode="lines", line=dict(color=RAW, width=1.5, dash="dot"))
    fig.add_scatter(x=p["target_ts"], y=p["predicted"], name=f"Predicted {HORIZON_H} h earlier",
                    mode="lines", line=dict(color=PRED, width=1.5))
    live = p[p["source"] == "live"].sort_values("made_at")
    if len(live):
        nxt = live.iloc[-1]
        fig.add_scatter(x=[nxt["made_at"], nxt["target_ts"]], y=[nxt["current"], nxt["predicted"]],
                        mode="lines+markers+text", name="Next 6 h forecast",
                        line=dict(color=PRED, width=3), marker=dict(size=[6, 11]),
                        text=["", f"  {nxt['predicted']:.0f}"], textposition="middle right",
                        showlegend=False)
    if show_glofas:
        g = t["glofas"][(t["glofas"]["station"] == sid) & (t["glofas"]["day"] >= since.normalize())]
        fig.add_scatter(x=g["day"] + pd.Timedelta(hours=12), y=g["discharge"], name="GloFAS (global model, daily)",
                        mode="lines+markers", line=dict(color=GLOFAS, width=1.5, shape="hvh"))
    replay_end = p.loc[p["source"] == "replay", "target_ts"].max()
    if pd.notna(replay_end) and replay_end > since:
        fig.add_vrect(x0=since, x1=replay_end, fillcolor="#f2f2f2", line_width=0, layer="below",
                      annotation_text="replay (backtest)", annotation_position="top left")
    fig.update_layout(title=f"{NAMES[sid]}: actual flow vs what the model predicted",
                      yaxis_title="Flow (m³/s)", **LAYOUT)
    return fig


def rain_chart(t, sid, days):
    since = pd.Timestamp.now(tz=LOCAL_TZ) - pd.Timedelta(days=days)
    w = t["weather"][(t["weather"]["station"] == sid) & (t["weather"]["ts"] >= since)].copy()
    future = w["ts"] > pd.Timestamp.now(tz=LOCAL_TZ)
    fig = go.Figure()
    fig.add_bar(x=w.loc[~future, "ts"], y=w.loc[~future, "precip_mm"], name="Rain (recent)",
                marker_color=RAIN)
    fig.add_bar(x=w.loc[future, "ts"], y=w.loc[future, "precip_mm"], name="Rain (forecast)",
                marker_color=RAIN, opacity=0.4)
    fig.update_layout(title="Rain at the gauge (the main driver of rising rivers)",
                      yaxis_title="mm per hour", bargap=0.1, **LAYOUT)
    return fig


def error_chart(t, sid):
    p = t["predictions"].dropna(subset=["actual"])
    if sid != "all":
        p = p[p["station"] == sid]
    daily = (p.set_index("target_ts").groupby(pd.Grouper(freq="1D"))
             [["err_base", "err_raw", "err_model"]].mean().dropna())
    fig = go.Figure()
    for col, name, color, dash in [("err_base", "No model (assume no change)", BASE, "dash"),
                                   ("err_raw", "Model only", RAW, "dot"),
                                   ("err_model", "Model + self-correction", PRED, "solid")]:
        fig.add_scatter(x=daily.index, y=daily[col], name=name, mode="lines+markers",
                        line=dict(color=color, width=2.5 if col == "err_model" else 1.5, dash=dash))
    where = "all rivers" if sid == "all" else NAMES[sid]
    fig.update_layout(title=f"Is the model earning its keep? Average daily error, {where}",
                      yaxis_title="Average error (% of actual flow)", **LAYOUT)
    return fig


LAYOUT = dict(template="plotly_white", height=360, margin=dict(l=60, r=20, t=60, b=40),
              legend=dict(orientation="h", y=-0.18), hovermode="x unified")


def refresh(sid, days, show_raw, show_glofas, err_scope):
    t = load()
    err_sid = sid if err_scope == "This river" else "all"
    return (headline(t), overview(t), flow_chart(t, sid, days, show_raw, show_glofas),
            rain_chart(t, sid, days), error_chart(t, err_sid))


# -------------------------------------------------------------------- UI
with gr.Blocks(title="Fraser Valley River Watch") as demo:
    gr.Markdown(
        "# Fraser Valley River Watch: 6-hour river-flow outlook\n"
        "**For:** municipal emergency managers and public-works duty officers in Metro Vancouver "
        "and the Fraser Valley.  \n**Decision:** in the next 6 hours, do we escalate? That means "
        "inspecting culverts and debris screens, briefing crews, pre-positioning sandbags, warning residents.  \n"
        "**Why now:** December is atmospheric-river season. In November 2021 the Nooksack River (Washington) "
        "overflowed across the border into the Sumas Prairie, and crews had only hours to respond. "
        "The Nooksack is included here as a cross-border early warning.")
    status = gr.Markdown()
    table = gr.Dataframe(label="All rivers, sorted by predicted rise", interactive=False, wrap=True)
    with gr.Row():
        sid = gr.Dropdown([(v, k) for k, v in NAMES.items()], value="08MH001", label="River")
        days = gr.Radio([("24 hours", 1), ("3 days", 3), ("7 days", 7), ("14 days", 14)],
                        value=7, label="Time window")
        show_raw = gr.Checkbox(value=False, label="Show model before self-correction")
        show_glofas = gr.Checkbox(value=False, label="Compare with GloFAS global forecast")
    flow = gr.Plot()
    rain = gr.Plot()
    err_scope = gr.Radio(["This river", "All rivers"], value="All rivers", label="Error chart covers")
    err = gr.Plot()
    gr.Markdown(
        "**How it works:** every hour a GitHub Action collects data from four sources into one SQLite "
        "database: river flow from Environment and Climate Change Canada (6 rivers) and the US Geological "
        "Survey (Nooksack), weather from Open-Meteo, and the Copernicus GloFAS global flood forecast "
        "(via Open-Meteo). It then retrains a gradient-boosting "
        "model and predicts each river 6 hours ahead. Each prediction is then **self-corrected** using "
        "the model's own average error on that river over the last 12 checked predictions. "
        "This page re-reads the database every 5 minutes.  \n"
        "**Limits:** alert levels are illustrative, based on predicted % rise. They are **not** official "
        "BC River Forecast Centre thresholds. River data is provisional and about 1–2 hours behind "
        "real time. Grey shading marks a replay of past days, used to build the error history. "
        "Always check official advisories.  \n"
        "**Sources:** [ECCC real-time hydrometric data](https://api.weather.gc.ca/collections/hydrometric-realtime) · "
        "[USGS Water Services](https://waterservices.usgs.gov/) · [Open-Meteo](https://open-meteo.com/) · "
        "[GloFAS via Open-Meteo Flood API](https://open-meteo.com/en/docs/flood-api)")

    inputs = [sid, days, show_raw, show_glofas, err_scope]
    outputs = [status, table, flow, rain, err]
    demo.load(refresh, inputs, outputs)
    for c in inputs:
        c.change(refresh, inputs, outputs)
    gr.Timer(REFRESH_S).tick(refresh, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
