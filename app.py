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
                       "predictions": ["made_at", "target_ts"], "pipeline_runs": ["run_at"],
                       "model_runs": ["trained_at"]}.items():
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
    last_obs = t["river_obs"].groupby("station")["ts"].max()
    now = pd.Timestamp.now(tz=LOCAL_TZ)
    rows = []
    for sid in STATIONS:
        s = live[live["station"] == sid].sort_values("made_at")
        if s.empty:
            continue
        last = s.iloc[-1]
        change = last["predicted_raw"] / last["current"] - 1
        status, action = status_of(change)
        checked = t["predictions"][(t["predictions"]["station"] == sid)].dropna(subset=["actual"])
        recent = checked.sort_values("target_ts").tail(24)        # last 24 checked predictions
        seen = last_obs.get(sid)
        age_h = (now - seen).total_seconds() / 3600 if seen is not None else None
        reading = "—" if seen is None else f"{seen:%a %H:%M}" + (" ⚠ stale" if age_h > 6 else "")
        if age_h is None or age_h > 6:     # don't raise or clear an alert on old data
            status, action = "⚪ Data delayed", "Feed delayed: check the gauge on the Environment Canada site"
            change = -9
        rows.append({"River": NAMES[sid],
                     "Last reading": reading,
                     "Flow now (m³/s)": round(last["current"], 1),
                     f"Predicted in {HORIZON_H} h": round(last["predicted_raw"], 1),
                     "Change": "—" if change == -9 else f"{change:+.0%}",
                     "Status": status,
                     "Suggested action": action,
                     "Model error, last 24 h": "—" if recent.empty else f"{recent['err_raw'].mean():.1f}%",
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
    n_late = ov["Status"].str.contains("delayed").sum() if len(ov) else 0
    n_ok = len(ov) - n_late
    if n_act:
        msg = f"**{n_act} river(s) rising fast. Consider acting now.**"
    elif n_watch:
        msg = f"**{n_watch} river(s) rising. Watch closely over the next {HORIZON_H} hours.**"
    else:
        msg = (f"**The {n_ok} river{'s' if n_ok != 1 else ''} with current data "
               f"{'are' if n_ok != 1 else 'is'} steady or falling over the next {HORIZON_H} hours.**")
    if n_late:
        msg += f" ⚪ {n_late} river(s) have delayed data. See 'Last reading'."
    v = t["model_runs"]["version"].max()
    n = t["model_runs"].loc[t["model_runs"]["version"].idxmax(), "n_train"] if len(t["model_runs"]) else 0
    return (f"{msg}\n\nLatest river reading: {obs:%a %d %b, %H:%M} (Pacific) · "
            f"pipeline last ran {mins} min ago · model v{v}, trained on {n:,} river-hours of data")


def flow_chart(t, sid, days, show_glofas):
    since = pd.Timestamp.now(tz=LOCAL_TZ) - pd.Timedelta(days=days)
    obs = t["river_obs"][(t["river_obs"]["station"] == sid) & (t["river_obs"]["ts"] >= since)]
    p = t["predictions"][(t["predictions"]["station"] == sid) & (t["predictions"]["target_ts"] >= since)]
    fig = go.Figure()
    fig.add_scatter(x=obs["ts"], y=obs["discharge"], name="Actual flow", mode="lines",
                    line=dict(color=ACTUAL, width=2.5))
    p = p.sort_values("target_ts")
    checked, waiting = p[p["actual"].notna()], p[p["actual"].isna()]
    # Checked predictions: their 6 hours have passed, so we can compare with blue.
    fig.add_scatter(x=checked["target_ts"], y=checked["predicted_raw"],
                    name=f"Predicted {HORIZON_H} h earlier (checked)",
                    mode="lines", line=dict(color=PRED, width=1.5))
    # Waiting predictions: made in the last few hours, for times that haven't happened yet.
    if len(waiting):
        last = waiting.iloc[-1]
        first = waiting.iloc[0]          # start the dotted line at the reading it was made from
        wx = [first["made_at"]] + list(waiting["target_ts"])
        wy = [first["current"]] + list(waiting["predicted_raw"])
        fig.add_scatter(x=wx, y=wy,
                        name="Predicted, waiting to be checked",
                        mode="lines+markers", line=dict(color=PRED, width=2, dash="dot"),
                        marker=dict(size=[0] + [5] * (len(waiting) - 1) + [11]))
        fig.add_annotation(x=last["target_ts"], y=last["predicted_raw"],
                           text=f"latest forecast: {last['predicted_raw']:.0f}",
                           showarrow=False, xanchor="left", xshift=8, font=dict(color=PRED))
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
    for col, name, color, dash in [("err_base", "No model (assume the river won't change)", BASE, "dash"),
                                   ("err_raw", "Model (retrained every hour)", PRED, "solid")]:
        fig.add_scatter(x=daily.index, y=daily[col], name=name, mode="lines+markers",
                        line=dict(color=color, width=2.5 if col == "err_raw" else 1.5, dash=dash))
    where = "all rivers" if sid == "all" else NAMES[sid]
    gain = 1 - p["err_raw"].mean() / p["err_base"].mean() if len(p) else 0
    fig.update_layout(title=f"Is the model earning its keep? Daily error, {where}: "
                            f"overall {gain:.0%} lower than assuming no change",
                      yaxis_title="Average error (% of actual flow)", **LAYOUT)
    return fig


def model_history(t):
    """One row per model version: when it was trained, on how much data, and how
    accurate its predictions turned out once the real flow was known."""
    runs = t["model_runs"].rename(columns={"version": "model_version"})
    p = t["predictions"]
    checked = (p.dropna(subset=["actual"]).groupby("model_version")
               .agg(n_checked=("actual", "size"), err_model=("err_raw", "mean"),
                    err_base=("err_base", "mean")).reset_index())
    made = p.groupby("model_version").size().rename("n_made").reset_index()
    h = runs.merge(made, on="model_version", how="left").merge(checked, on="model_version", how="left")
    return h.sort_values("model_version")


def history_chart(t):
    """Per day: how much lower the model's error was than the 'no change' guess.
    Both errors are measured against the actual flow, for the same predictions."""
    p = t["predictions"].dropna(subset=["actual"])
    daily = (p.set_index("target_ts").groupby(pd.Grouper(freq="1D"))
             [["err_base", "err_raw"]].mean().dropna())
    gain = (1 - daily["err_raw"] / daily["err_base"]) * 100
    today = pd.Timestamp.now(tz=LOCAL_TZ).normalize()
    colors = [PRED if g >= 0 else BASE for g in gain]
    fig = go.Figure()
    fig.add_bar(x=gain.index, y=gain.values,
                marker=dict(color=colors, opacity=[0.45 if d >= today else 1 for d in gain.index]),
                text=[f"{g:+.0f}%" for g in gain.values], textposition="outside",
                customdata=daily[["err_raw", "err_base"]].values,
                hovertemplate="%{x|%a %d %b}<br>model error %{customdata[0]:.1f}%"
                              "<br>no-model error %{customdata[1]:.1f}%<br>model better by %{y:.0f}%<extra></extra>")
    fig.add_hline(y=0, line_color="#888", line_width=1)
    fig.update_layout(title="How much better than assuming no change? Model's advantage, by day "
                            "(today's bar is faded: still being checked)",
                      yaxis_title="% lower error than 'no change'", showlegend=False,
                      yaxis_range=[min(0, gain.min()) - 10, gain.max() + 15],
                      **{**LAYOUT, "hovermode": "closest"})
    return fig


def history_table(t):
    h = model_history(t)
    h = h[h["n_made"].fillna(0) > 0].tail(8).iloc[::-1]   # versions that made predictions
    def fmt(x):
        return "waiting for actual flow" if pd.isna(x) else f"{x:.1f}%"
    return pd.DataFrame({
        "Version": "v" + h["model_version"].astype(str),
        "Trained (Pacific)": h["trained_at"].dt.strftime("%a %d %b %H:%M"),
        "Trained on (river-hours)": h["n_train"].map("{:,}".format),
        "Predictions made": h["n_made"].fillna(0).astype(int),
        "Checked so far": h["n_checked"].fillna(0).astype(int),
        "Model error": h["err_model"].map(fmt),
        "No-model error": h["err_base"].map(fmt),
    })


def history_summary(t):
    runs = t["model_runs"].sort_values("version")
    live = runs[runs["source"] == "live"]
    if live.empty:
        return ""
    latest = live.iloc[-1]
    day_ago = live[live["trained_at"] <= latest["trained_at"] - pd.Timedelta(hours=24)]
    grown = (f", {latest['n_train'] - day_ago.iloc[-1]['n_train']:,} more river-hours than 24 hours earlier"
             if len(day_ago) else "")
    return (f"**The model has been retrained {len(runs)} times** ({len(live)} live hourly retrains "
            f"plus {len(runs) - len(live)} replay days). Latest: **v{latest['version']}**, trained "
            f"{latest['trained_at']:%a %H:%M} on {latest['n_train']:,} river-hours{grown}. "
            f"Each version's predictions are checked 6 hours later against the real flow.")


LAYOUT = dict(template="plotly_white", height=360, margin=dict(l=60, r=20, t=60, b=40),
              legend=dict(orientation="h", y=-0.18), hovermode="x unified")


def refresh(sid, days, show_glofas, err_scope):
    t = load()
    err_sid = sid if err_scope == "This river" else "all"
    return (headline(t), overview(t), flow_chart(t, sid, days, show_glofas),
            rain_chart(t, sid, days), error_chart(t, err_sid),
            history_summary(t), history_chart(t), history_table(t))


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
    with gr.Row():
        show_glofas = gr.Checkbox(value=False, label="Compare with GloFAS global forecast (green line)")
    flow = gr.Plot()
    rain = gr.Plot()
    err_scope = gr.Radio(["This river", "All rivers"], value="All rivers", label="Error chart covers")
    err = gr.Plot()
    gr.Markdown("## How the model updates itself")
    hist_md = gr.Markdown()
    hist_plot = gr.Plot()
    hist_table = gr.Dataframe(label="Latest model versions (newest first)", interactive=False, wrap=True)
    gr.Markdown(
        "**How it works:** every hour a GitHub Action collects data from four sources into one SQLite "
        "database: river flow from Environment and Climate Change Canada (6 rivers) and the US Geological "
        "Survey (Nooksack), weather from Open-Meteo, and the Copernicus GloFAS global flood forecast "
        "(via Open-Meteo). It then **retrains** a gradient-boosting "
        "model on all data collected so far and predicts each river 6 hours ahead, so the model updates "
        "itself every hour. Every prediction is later checked against what the river actually did "
        "(orange vs blue above; error chart). This page re-reads the database every 5 minutes.  \n"
        "**Limits:** alert levels are illustrative, based on predicted % rise. They are **not** official "
        "BC River Forecast Centre thresholds. River data is provisional and about 1–2 hours behind "
        "real time. Grey shading marks a replay of past days, used to build the error history. "
        "Always check official advisories.  \n"
        "**Sources:** [ECCC real-time hydrometric data](https://api.weather.gc.ca/collections/hydrometric-realtime) · "
        "[USGS Water Services](https://waterservices.usgs.gov/) · [Open-Meteo](https://open-meteo.com/) · "
        "[GloFAS via Open-Meteo Flood API](https://open-meteo.com/en/docs/flood-api)")

    inputs = [sid, days, show_glofas, err_scope]
    outputs = [status, table, flow, rain, err, hist_md, hist_plot, hist_table]
    demo.load(refresh, inputs, outputs)
    for c in inputs:
        c.change(refresh, inputs, outputs)
    gr.Timer(REFRESH_S).tick(refresh, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
