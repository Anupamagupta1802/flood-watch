---
title: Fraser Valley River Watch
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Fraser Valley River Watch

A 6-hour river-flow outlook for emergency managers in Metro Vancouver and the Fraser Valley.

* **Data (3 sources, one SQLite database):** Environment and Climate Change Canada real-time
  hydrometric data · Open-Meteo weather · GloFAS flood forecast via the Open-Meteo Flood API.
* **Refresh:** a GitHub Action (`.github/workflows/update.yml`) runs `update.py` every hour.
  It collects new data, retrains the model, predicts 6 hours ahead, self-corrects, and commits `data/flood.db`.
* **Dashboard:** `app.py` (Gradio) reads `data/flood.db` and refreshes every 5 minutes.

Alert levels are illustrative and are not official BC River Forecast Centre thresholds.
