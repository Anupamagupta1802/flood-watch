"""Offline test: run the real pipeline against FAKE versions of the three APIs.

The fake APIs return data in exactly the same shape as the real ones, but
generated from a simple rain -> river model, so the pipeline can be tested
without internet. Usage:  python tests/simulate.py [hours_of_live_runs]
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import update  # noqa: E402
from stations import STATIONS  # noqa: E402

rng = np.random.default_rng(3)
START = datetime(2026, 11, 1, tzinfo=timezone.utc)
HOURS = pd.date_range(START, periods=24 * 50, freq="1h", tz="UTC")

# Rain: dry spells plus a few atmospheric-river storms
rain = np.zeros(len(HOURS))
for s in rng.choice(len(HOURS) - 48, 9, replace=False):
    dur = rng.integers(12, 40)
    rain[s:s + dur] += rng.gamma(2, 1.5, dur)
rain += (rng.random(len(HOURS)) < 0.08) * rng.gamma(1, 0.6, len(HOURS))

BASE = {"08MH001": 40, "08MH029": 2, "08MF005": 950, "08MH002": 18, "08GA030": 35, "08GA022": 140}
SPEED = {"08MH001": 0.12, "08MH029": 0.05, "08MF005": 0.01, "08MH002": 0.15, "08GA030": 0.18, "08GA022": 0.08}
FLOW = {}
for sid in STATIONS:
    q, store = [], 0.0
    for r in rain:                       # linear-reservoir river response to rain
        store = store * (1 - SPEED[sid]) + r
        q.append(BASE[sid] * (1 + 0.08 * store) * rng.normal(1, 0.01))
    FLOW[sid] = pd.Series(q, index=HOURS)


def fake_river(station, start, end):
    s = FLOW[station][(FLOW[station].index >= start) & (FLOW[station].index <= end - timedelta(hours=2))]
    df = s.reset_index()
    df.columns = ["time", "discharge"]
    df["ts"] = df["time"].dt.strftime(update.TS_FMT)
    df["station"], df["level"] = station, np.log(df["discharge"])
    return df[["station", "ts", "discharge", "level"]]


def make_fake_weather(clock):
    def fake_weather(station, info, past_days):
        lo, hi = clock["now"] - timedelta(days=past_days), clock["now"] + timedelta(days=2)
        mask = (HOURS >= lo) & (HOURS < hi)
        noise = np.where(HOURS[mask] > clock["now"], rng.normal(1, 0.3, mask.sum()).clip(0), 1)
        return pd.DataFrame({"station": station, "ts": HOURS[mask].strftime(update.TS_FMT),
                             "precip_mm": (rain[mask] * noise).round(2), "temp_c": 6.0,
                             "snow_cm": 0.0})
    return fake_weather


def fake_glofas(station, info, past_days):
    days = pd.date_range(START, periods=50, freq="1D")
    return pd.DataFrame({"station": station, "day": days.strftime("%Y-%m-%d"),
                         "discharge": FLOW[station].resample("1D").mean().values[:50] * 1.3})


if __name__ == "__main__":
    live_hours = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    update.DB = Path(__file__).resolve().parent.parent / "data" / "flood.db"
    if update.DB.exists():
        update.DB.unlink()
    clock = {"now": START + timedelta(days=36)}
    update.fetch_river, update.fetch_glofas = fake_river, fake_glofas
    update.fetch_weather = make_fake_weather(clock)
    for h in range(live_hours):
        clock["now"] = START + timedelta(days=36, hours=h)
        print(f"\n===== simulated run at {clock['now']:%Y-%m-%d %H:%M} UTC =====")
        update.main(now=clock["now"])
