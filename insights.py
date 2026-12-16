import pandas as pd, requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

session = requests.Session()
session.headers.update({"User-Agent": "forest-monitor-student-project/1.0", "Connection": "close"})
session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1,
                                                        status_forcelist=[429, 500, 502, 503, 504])))

def get(url, **params):
    r = session.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def weather(lat, lon):
    d = get("https://api.open-meteo.com/v1/forecast", latitude=lat, longitude=lon,
            daily="temperature_2m_max,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
            past_days=14, forecast_days=7, timezone="auto")["daily"]
    df = pd.DataFrame(d).set_index("time")
    df.columns = ["temp", "humidity", "rain", "wind"]
    return df.dropna()

def fire_risk(df):
    """Simple 0-100 screening score. Not an official fire danger index."""
    recent_rain = df.rain.rolling(7, min_periods=1).sum()
    score = (((df.temp - 20) / 20).clip(0, 1) * 30 + ((80 - df.humidity) / 60).clip(0, 1) * 30
             + (df.wind / 40).clip(0, 1) * 20 + (1 - recent_rain / 30).clip(0, 1) * 20)
    return score.tail(7).round()

def health_risks(df):
    w = df.tail(14)
    t, h, rain = w.temp.mean(), w.humidity.mean(), w.rain.sum()
    now = f"(last 2 weeks and forecast: {t:.1f} C, {h:.0f}% humidity, {rain:.0f} mm rain)"
    out = []
    if h > 75 and 18 < t < 32:
        out.append((f"Fungal disease risk {now}", "Improve drainage and remove infected material"))
    if rain < 10 and t > 28:
        out.append((f"Drought and wood borer risk {now}",
                    "Inspect for bore holes and dieback, conserve soil moisture"))
    elif rain < 10:
        out.append((f"Dry spell, mild heat stress {now}", "Monitor young trees and soil moisture"))
    if not out:
        out.append((f"No disease trigger {now}", "Continue routine inspection"))
    return out

def records(lat, lon, kingdom, years, limit=15):
    d = get("https://api.gbif.org/v1/occurrence/search", limit=0, kingdomKey=kingdom, year=years,
            decimalLatitude=f"{lat-0.25},{lat+0.25}", decimalLongitude=f"{lon-0.25},{lon+0.25}",
            facet="speciesKey", facetLimit=limit)
    counts = d["facets"][0]["counts"] if d["facets"] else []
    return d["count"], {c["name"]: c["count"] for c in counts}

def species_table(lat, lon, kingdom):
    new_total, new = records(lat, lon, kingdom, "2021,2025")
    old_total, old = records(lat, lon, kingdom, "2016,2020", 300)
    rows = []
    for key, n in new.items():
        s = get(f"https://api.gbif.org/v1/species/{key}")
        share, before = n / new_total, old.get(key, 0) / max(old_total, 1)
        trend = ("not enough data" if key not in old or old[key] < 5 else
                 "reported more" if share > 1.25 * before else
                 "reported less" if share < 0.75 * before else "similar")
        rows.append({"species": s.get("canonicalName"), "common name": s.get("vernacularName", ""),
                     "records 2021-25": n, "records 2016-20": old.get(key), "trend": trend})
    return pd.DataFrame(rows)

def action_plan(loss_pct, became, score):
    plan = []
    if loss_pct > 20:
        plan.append("Urgent: field-verify within a week and report to the forest department")
    elif loss_pct > 0:
        plan.append("Field-verify flagged tiles and re-image monthly")
    else:
        plan.append("No loss supplied or detected: keep routine monitoring")
    fixes = {"AnnualCrop": "Check for farm encroachment; map boundaries, promote agroforestry",
             "PermanentCrop": "Check plantation permits; keep native buffer strips",
             "Pasture": "Manage grazing with fencing and rotation",
             "Residential": "Review land-use permissions and enforce buffer zones",
             "Industrial": "Check environmental clearance and compensatory planting",
             "Highway": "Patrol road edges and add wildlife crossings",
             "HerbaceousVegetation": "Assist regeneration with native saplings"}
    plan += [fixes[k] for k in became if k in fixes]
    if score >= 60:
        plan += ["Clear firebreaks and dry litter", "Add fire watch and restrict open flames"]
    plan.append("Involve local communities in patrolling and restoration")
    return plan
