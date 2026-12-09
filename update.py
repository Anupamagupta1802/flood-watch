"""Data pipeline: run every hour by GitHub Actions (.github/workflows/update.yml).

Each run does five things, in order:
  1. COLLECT  river flow from Environment Canada (source 1)
              river flow from the US Geological Survey (source 2)
              weather (rain, snow, temperature) from Open-Meteo (source 3)
              an independent global flood forecast, GloFAS via Open-Meteo (source 4)
  2. STORE    everything in ONE SQLite database: data/flood.db
  3. LEARN    retrain the model on all the history collected so far
  4. PREDICT  each river's flow 6 hours ahead
  5. LOG      what happened, so the dashboard can show how fresh the data is

Run it yourself:  python update.py
"""
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor

from stations import BACKFILL_DAYS, HORIZON_H, STATIONS

DB = Path(__file__).parent / "data" / "flood.db"
TS_FMT = "%Y-%m-%d %H:%M:%S"           # every time is stored as UTC text
BACKTEST_DAYS = 10                     # on the first run, replay the last 10 days
CORRECTION_WINDOW = 12                 # learn from the last 12 checked predictions
CORRECTION_STRENGTH = 0.0              # OFF. Tested on live data (Dec 9): nudging predictions
                                       # by recent errors made them WORSE (errors after storms
                                       # flip direction quickly), so the model's own prediction
                                       # is used. The model still updates itself: it is
                                       # retrained every hour on the newest data.

SCHEMA = """
CREATE TABLE IF NOT EXISTS river_obs (
    station TEXT, ts TEXT, discharge REAL, level REAL,
    PRIMARY KEY (station, ts));
CREATE TABLE IF NOT EXISTS weather (
    station TEXT, ts TEXT, precip_mm REAL, temp_c REAL, snow_cm REAL, fetched_at TEXT,
    PRIMARY KEY (station, ts));
CREATE TABLE IF NOT EXISTS glofas (
    station TEXT, day TEXT, discharge REAL, fetched_at TEXT,
    PRIMARY KEY (station, day));
CREATE TABLE IF NOT EXISTS predictions (
    station TEXT, made_at TEXT, target_ts TEXT, current REAL,
    predicted_raw REAL, correction REAL, predicted REAL,
    model_version INTEGER, source TEXT,
    PRIMARY KEY (station, made_at, source));
CREATE TABLE IF NOT EXISTS model_runs (
    version INTEGER PRIMARY KEY, trained_at TEXT, n_train INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_at TEXT PRIMARY KEY, river_rows INTEGER, weather_rows INTEGER,
    glofas_rows INTEGER, status TEXT, message TEXT);
"""

session = requests.Session()
session.headers["User-Agent"] = "flood-watch-teaching-demo (github actions)"


def get_json(url, params, tries=3):
    """GET with retries: public APIs sometimes time out; one failure shouldn't kill the run."""
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, params=params, timeout=(10, 60))   # 10 s to connect, 60 s to read
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            if attempt == tries:
                raise
            print(f"  retry {attempt} after error: {exc}")
            time.sleep(3 * attempt)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- 1. COLLECT
def fetch_river(station, start, end) -> pd.DataFrame:
    """Source 1: ECCC real-time hydrometric data (5-minute readings -> hourly means)."""
    url = "https://api.weather.gc.ca/collections/hydrometric-realtime/items"
    params = {"f": "json", "STATION_NUMBER": station, "limit": 10000,
              "datetime": f"{iso(start)}/{iso(end)}"}
    rows = []
    while url:                                   # the API pages long results: follow "next"
        data = get_json(url, params)
        rows += [f["properties"] for f in data.get("features", [])]
        nxt = [l["href"] for l in data.get("links", []) if l.get("rel") == "next"]
        url, params = (nxt[0], None) if nxt and data.get("features") else (None, None)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["DATETIME"], utc=True)
    hourly = (df.set_index("time")[["DISCHARGE", "LEVEL"]].astype(float)
              .resample("1h").mean().dropna(subset=["DISCHARGE"]))
    hourly = hourly.reset_index()
    hourly["ts"] = hourly["time"].dt.strftime(TS_FMT)
    hourly["station"] = station
    return hourly.rename(columns={"DISCHARGE": "discharge", "LEVEL": "level"})[
        ["station", "ts", "discharge", "level"]]


CFS_TO_M3S = 0.0283168      # USGS reports cubic feet per second


def fetch_usgs(site, start, end) -> pd.DataFrame:
    """Source 2: USGS instantaneous values (15-minute readings -> hourly means, in m3/s)."""
    hours = max(1, int((end - start).total_seconds() // 3600) + 1)
    data = get_json("https://waterservices.usgs.gov/nwis/iv/", {
        "sites": site, "parameterCd": "00060", "format": "json",
        "period": f"P{hours // 24 + 1}D" if hours > 72 else f"PT{hours}H",
    })
    series = data["value"]["timeSeries"]
    values = series[0]["values"][0]["value"] if series else []
    df = pd.DataFrame(values)
    if df.empty:
        return pd.DataFrame()
    df["time"] = pd.to_datetime(df["dateTime"], utc=True)
    df["discharge"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["discharge"] > -999000]                       # USGS "no data" code
    hourly = (df.set_index("time")["discharge"].mul(CFS_TO_M3S)
              .resample("1h").mean().dropna().reset_index())
    hourly["ts"] = hourly["time"].dt.strftime(TS_FMT)
    hourly["station"], hourly["level"] = site, None
    return hourly[["station", "ts", "discharge", "level"]]


def fetch_weather(station, info, past_days) -> pd.DataFrame:
    """Source 3: Open-Meteo hourly weather at the gauge: recent hours + 48 h forecast."""
    data = get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": info["lat"], "longitude": info["lon"],
        "hourly": "precipitation,temperature_2m,snowfall",
        "past_days": past_days, "forecast_days": 2, "timezone": "UTC",
    })
    h = data["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(h["time"]).strftime(TS_FMT),
                       "precip_mm": h["precipitation"], "temp_c": h["temperature_2m"],
                       "snow_cm": h["snowfall"]})
    df["station"] = station
    return df


def fetch_glofas(station, info, past_days) -> pd.DataFrame:
    """Source 4: GloFAS daily river-discharge forecast (an independent global model)."""
    data = get_json("https://flood-api.open-meteo.com/v1/flood", {
        "latitude": info["lat"], "longitude": info["lon"], "daily": "river_discharge",
        "past_days": past_days, "forecast_days": 7,
    })
    d = data["daily"]
    return pd.DataFrame({"station": station, "day": d["time"], "discharge": d["river_discharge"]})


def upsert(con, table, df, keys):
    """Insert rows; if the key already exists, overwrite it (data gets revised)."""
    if df.empty:
        return 0
    cols = list(df.columns)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in keys)
    sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
           f"ON CONFLICT({', '.join(keys)}) DO UPDATE SET {updates}")
    con.executemany(sql, df.astype(object).where(df.notna(), None).values.tolist())
    return len(df)


def collect(con, now):
    counts, problems = {"river": 0, "weather": 0, "glofas": 0}, []
    stamp = now.strftime(TS_FMT)

    for sid, info in STATIONS.items():
        last = con.execute("SELECT MAX(ts) FROM river_obs WHERE station=?", (sid,)).fetchone()[0]
        past_days = BACKFILL_DAYS + 1 if last is None else 3      # new river -> fetch 30 days
        start = (now - timedelta(days=BACKFILL_DAYS) if last is None
                 else datetime.strptime(last, TS_FMT).replace(tzinfo=timezone.utc) - timedelta(hours=6))
        river_fetch = fetch_usgs if info["source"] == "USGS" else fetch_river
        for label, job in [
            ("river", lambda: river_fetch(sid, start, now)),
            ("weather", lambda: fetch_weather(sid, info, past_days).assign(fetched_at=stamp)),
            ("glofas", lambda: fetch_glofas(sid, info, past_days).assign(fetched_at=stamp)),
        ]:
            try:
                df = job()
                table = {"river": "river_obs", "weather": "weather", "glofas": "glofas"}[label]
                keys = ["station", "day"] if label == "glofas" else ["station", "ts"]
                counts[label] += upsert(con, table, df, keys)
            except Exception as exc:                     # keep going with other sources
                problems.append(f"{label}/{sid}: {exc}")
                print(f"  PROBLEM {label}/{sid}: {exc}")
        print(f"  {sid} {info['name']}: collected")
    con.commit()
    return counts, problems


# ------------------------------------------------------------ 3. FEATURES
FEATURES = ["log_q", "chg_1h", "chg_3h", "chg_6h", "chg_24h",
            "rain_past6", "rain_past24", "rain_next6", "snow_next6", "temp"]


def station_frame(con, sid) -> pd.DataFrame:
    """One row per hour for one river: flow + weather + the features the model uses.

    Every feature is computed by THIS function for both training and live
    prediction (same code on both paths = train/serve consistency).
    """
    q = pd.read_sql("SELECT ts, discharge FROM river_obs WHERE station=?", con, params=(sid,))
    w = pd.read_sql("SELECT ts, precip_mm, temp_c, snow_cm FROM weather WHERE station=?", con, params=(sid,))
    if q.empty:
        return pd.DataFrame()
    for d in (q, w):
        d["ts"] = pd.to_datetime(d["ts"])
    start = q["ts"].min()
    end = max(q["ts"].max(), w["ts"].max() if len(w) else q["ts"].max())
    f = pd.DataFrame(index=pd.date_range(start, end, freq="1h"))
    f["q"] = q.set_index("ts")["discharge"]
    f = f.join(w.set_index("ts"))

    lq = np.log(f["q"].clip(lower=0.01))
    f["log_q"] = lq
    for h in (1, 3, 6, 24):
        f[f"chg_{h}h"] = lq - lq.shift(h)                   # how fast it's rising/falling
    rain = f["precip_mm"]
    f["rain_past6"] = rain.rolling(6, min_periods=1).sum()
    f["rain_past24"] = rain.rolling(24, min_periods=1).sum()
    f["rain_next6"] = sum(rain.shift(-k) for k in range(1, 7))   # forecast rain
    f["snow_next6"] = sum(f["snow_cm"].shift(-k) for k in range(1, 7))
    f["temp"] = f["temp_c"]
    # Target: change in log-flow over the next 6 hours (works for big and small rivers alike)
    f["target"] = lq.shift(-HORIZON_H) - lq
    f["station"] = sid
    return f


def all_frames(con):
    return {sid: station_frame(con, sid) for sid in STATIONS}


def training_rows(frames, before=None):
    parts = []
    for f in frames.values():
        if f.empty:
            continue
        rows = f.dropna(subset=["target", "log_q"])
        if before is not None:                              # only data we'd have had back then
            rows = rows[rows.index + pd.Timedelta(hours=HORIZON_H) < before]
        parts.append(rows)
    return pd.concat(parts) if parts else pd.DataFrame()


def train(rows):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          min_samples_leaf=30, l2_regularization=1.0,
                                          random_state=0)
    return model.fit(rows[FEATURES], rows["target"])


def new_version(con, n_train, source, when):
    v = (con.execute("SELECT COALESCE(MAX(version), 0) FROM model_runs").fetchone()[0]) + 1
    con.execute("INSERT INTO model_runs VALUES (?,?,?,?)", (v, when, n_train, source))
    return v


# --------------------------------------------------- 4. PREDICT + SELF-CORRECT
def recent_correction(con, sid, as_of):
    """The model's average mistake on this river over its last checked predictions.

    A prediction is 'checked' once its target time has passed and we know the
    real flow. If the model has been, say, 8% too low lately, we nudge the
    next prediction up. This is how the system corrects itself between retrains.
    """
    rows = con.execute("""
        SELECT p.predicted_raw, o.discharge FROM predictions p
        JOIN river_obs o ON o.station = p.station AND o.ts = p.target_ts
        WHERE p.station = ? AND p.target_ts <= ?
        ORDER BY p.target_ts DESC LIMIT ?""", (sid, as_of, CORRECTION_WINDOW)).fetchall()
    if len(rows) < 3:
        return 0.0
    errs = [np.log(max(a, 0.01)) - np.log(max(p, 0.01)) for p, a in rows]
    return CORRECTION_STRENGTH * float(np.mean(errs))


def predict_row(model, con, sid, t, row, version, source):
    q_now = float(row["q"])
    raw = q_now * float(np.exp(model.predict(row[FEATURES].to_frame().T.astype(float))[0]))
    corr = recent_correction(con, sid, t.strftime(TS_FMT))
    pred = raw * float(np.exp(corr))
    con.execute("""INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)
        ON CONFLICT(station, made_at, source) DO UPDATE SET
          target_ts=excluded.target_ts, current=excluded.current,
          predicted_raw=excluded.predicted_raw, correction=excluded.correction,
          predicted=excluded.predicted, model_version=excluded.model_version""",
        (sid, t.strftime(TS_FMT), (t + pd.Timedelta(hours=HORIZON_H)).strftime(TS_FMT),
         q_now, raw, corr, pred, version, source))
    return q_now, pred


def backtest(con, frames, only=None):
    """First run only: replay the last 10 days hour by hour, as if the system had
    been running then. Each day the model is retrained on everything before
    that day. Gives the dashboard a predicted-vs-actual history from day one."""
    latest = max(f.index[f["q"].notna()].max() for f in frames.values() if not f.empty)
    day0 = (latest - pd.Timedelta(days=BACKTEST_DAYS)).normalize()
    for d in range(BACKTEST_DAYS + 1):
        day = day0 + pd.Timedelta(days=d)
        rows = training_rows(frames, before=day)
        if len(rows) < 200:
            continue
        model = train(rows)
        version = new_version(con, len(rows), "replay", day.strftime(TS_FMT))
        for sid, f in frames.items():
            if f.empty or (only is not None and sid not in only):
                continue
            todays = f[(f.index >= day) & (f.index < day + pd.Timedelta(days=1)) & f["q"].notna()]
            for t, row in todays.iterrows():
                predict_row(model, con, sid, t, row, version, "replay")
        print(f"  replay {day.date()}: model v{version} trained on {len(rows)} rows")
    con.commit()


def predict_live(con, frames, now):
    rows = training_rows(frames)
    model = train(rows)
    version = new_version(con, len(rows), "live", now.strftime(TS_FMT))
    for sid, f in frames.items():
        if f.empty or f["q"].notna().sum() == 0:
            continue
        t = f.index[f["q"].notna()].max()                  # latest reading we have
        q_now, pred = predict_row(model, con, sid, t, f.loc[t], version, "live")
        print(f"  {STATIONS[sid]['name']}: now {q_now:.1f} -> {pred:.1f} m3/s at "
              f"{(t + pd.Timedelta(hours=HORIZON_H)):%H:%M} UTC  (model v{version})")
    con.commit()


# ------------------------------------------------------------------- MAIN
def main(now=None):
    now = now or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)

    print("1-2. Collecting from 3 sources into data/flood.db")
    counts, problems = collect(con, now)
    status = "ok" if not problems else ("failed" if counts["river"] == 0 else "partial")

    if counts["river"] or con.execute("SELECT COUNT(*) FROM river_obs").fetchone()[0]:
        frames = all_frames(con)
        have = {r[0] for r in con.execute("SELECT DISTINCT station FROM predictions")}
        new = {sid for sid, f in frames.items() if not f.empty and sid not in have}
        if new:
            print(f"3a. New river(s) {sorted(new)}: replaying the last 10 days")
            backtest(con, frames, only=new)
        print("3-4. Retraining and predicting 6 hours ahead")
        predict_live(con, frames, now)

    con.execute("INSERT OR REPLACE INTO pipeline_runs VALUES (?,?,?,?,?,?)",
                (now.strftime(TS_FMT), counts["river"], counts["weather"], counts["glofas"],
                 status, "; ".join(problems)[:1000]))
    con.commit()
    con.close()
    print(f"5. Done: {counts}  status={status}")
    if status == "failed":
        sys.exit(1)        # makes the GitHub Action show red and email you


if __name__ == "__main__":
    main()
