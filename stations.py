"""The rivers we watch. One place to change them.

Six Canadian rivers report flow every 5 minutes to Environment and Climate
Change Canada (ECCC). One US river, the Nooksack, reports every 15 minutes to
the US Geological Survey (USGS). In November 2021 the Nooksack overflowed
across the border into the Sumas Prairie, so it is an early warning for Sumas.
Coordinates are the gauge locations, used to ask Open-Meteo for the weather there.
"""

STATIONS = {
    "08MH001": {"name": "Chilliwack River at Vedder Crossing", "lat": 49.0974, "lon": -121.9675},
    "08MH029": {"name": "Sumas River near Huntingdon",         "lat": 49.0025, "lon": -122.2323},
    "08MF005": {"name": "Fraser River at Hope",                "lat": 49.3860, "lon": -121.4542},
    "08MH002": {"name": "Coquitlam River at Port Coquitlam",   "lat": 49.2652, "lon": -122.7815},
    "08GA030": {"name": "Seymour River near North Vancouver",  "lat": 49.3420, "lon": -123.0021},
    "08GA022": {"name": "Squamish River near Brackendale",     "lat": 49.7950, "lon": -123.2032},
    "12211200": {"name": "Nooksack River at Everson, WA (USGS)", "lat": 48.9179, "lon": -122.3479,
                 "source": "USGS"},
}
for _s in STATIONS.values():
    _s.setdefault("source", "ECCC")

HORIZON_H = 6          # we predict river flow 6 hours ahead
BACKFILL_DAYS = 30     # ECCC keeps about 30 days of real-time data

# Illustrative alert rules (NOT official BC River Forecast Centre thresholds):
# based on how much the flow is predicted to rise over the next 6 hours.
WATCH_RISE = 0.15      # +15% in 6 h  -> "Watch"
ACT_RISE = 0.40        # +40% in 6 h  -> "Act now"
