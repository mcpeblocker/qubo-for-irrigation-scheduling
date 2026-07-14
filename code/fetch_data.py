"""Fetch agro-meteorological and soil data for a cotton district in
Khorezm province, Uzbekistan (lower Amu Darya, Aral Sea basin).

Sources (measured / reanalysis products, none synthetic):
  1. NASA POWER daily agroclimatology API (MERRA-2 assimilation) -- T, RH,
     wind, solar radiation, precipitation.  https://power.larc.nasa.gov
  2. ISRIC SoilGrids 2.0 REST API -- volumetric water content at field
     capacity (wv0033) and wilting point (wv1500).  https://rest.isric.org
  3. FAO-56 (Allen et al. 1998) cotton crop coefficients and depletion
     fraction -- published values, encoded here.
  4. Groundwater capillary rise: mean mid-season flux measured in Khorezm
     cotton fields by Forkutsa et al. (2009, Irrig. Sci. 27), water table
     0.9-1.6 m -> approx 1.0-2.5 mm/day; we use their reported mean.

Outputs: data/weather_z*.csv, data/soil.json, data/site.json, raw API
responses under data/raw/ for provenance.
"""
import json
import math
import pathlib
import time

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# --- Site: three adjacent field zones along the Shavat canal system west of
# Urgench, Khorezm.  Path adjacency z1-z2-z3 (fields along one distributary).
ZONES = [
    {"id": 1, "lat": 41.55, "lon": 60.60},
    {"id": 2, "lat": 41.57, "lon": 60.63},
    {"id": 3, "lat": 41.59, "lon": 60.66},
]
ELEV_M = 100.0  # Urgench ~100 m a.s.l.
SEASON = ("20240415", "20240915")  # cotton season 2024, sowing mid-April

POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
    "?parameters=T2M,T2M_MAX,T2M_MIN,RH2M,WS2M,ALLSKY_SFC_SW_DWN,PRECTOTCORR"
    "&community=AG&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON"
)
SOILGRIDS_URL = (
    "https://rest.isric.org/soilgrids/v2.0/properties/query"
    "?lon={lon}&lat={lat}&property=wv0033&property=wv1500"
    "&depth=0-5cm&depth=5-15cm&depth=15-30cm&depth=30-60cm&depth=60-100cm"
    "&value=mean"
)


def fao56_et0(row, lat_rad, elev):
    """FAO-56 Penman-Monteith daily reference evapotranspiration (mm/day)."""
    t, tmax, tmin = row.T2M, row.T2M_MAX, row.T2M_MIN
    rh, u2, rs = row.RH2M, row.WS2M, row.ALLSKY_SFC_SW_DWN  # rs in MJ/m2/day
    doy = row.name.dayofyear

    es_tmax = 0.6108 * math.exp(17.27 * tmax / (tmax + 237.3))
    es_tmin = 0.6108 * math.exp(17.27 * tmin / (tmin + 237.3))
    es = (es_tmax + es_tmin) / 2
    ea = rh / 100.0 * es
    delta = 4098 * (0.6108 * math.exp(17.27 * t / (t + 237.3))) / (t + 237.3) ** 2
    p = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    gamma = 0.665e-3 * p

    # extraterrestrial + clear-sky radiation
    dr = 1 + 0.033 * math.cos(2 * math.pi / 365 * doy)
    dec = 0.409 * math.sin(2 * math.pi / 365 * doy - 1.39)
    ws = math.acos(-math.tan(lat_rad) * math.tan(dec))
    ra = (24 * 60 / math.pi) * 0.0820 * dr * (
        ws * math.sin(lat_rad) * math.sin(dec)
        + math.cos(lat_rad) * math.cos(dec) * math.sin(ws)
    )
    rso = (0.75 + 2e-5 * elev) * ra
    rns = 0.77 * rs
    sigma = 4.903e-9
    rnl = (
        sigma
        * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
        * (0.34 - 0.14 * math.sqrt(max(ea, 0)))
        * max(min(1.35 * rs / rso - 0.35, 1.0), 0.05)
    )
    rn = rns - rnl

    et0 = (0.408 * delta * rn + gamma * (900 / (t + 273)) * u2 * (es - ea)) / (
        delta + gamma * (1 + 0.34 * u2)
    )
    return max(et0, 0.0)


def cotton_kc(days_after_sowing):
    """FAO-56 single crop coefficient curve for cotton (Tables 11 & 12).
    Stage lengths (arid climate, April planting): 30/50/60/55 days.
    Kc_ini=0.35, Kc_mid=1.18, Kc_end=0.60."""
    d = days_after_sowing
    l_ini, l_dev, l_mid, l_late = 30, 50, 60, 55
    kc_ini, kc_mid, kc_end = 0.35, 1.18, 0.60
    if d <= l_ini:
        return kc_ini
    if d <= l_ini + l_dev:
        return kc_ini + (kc_mid - kc_ini) * (d - l_ini) / l_dev
    if d <= l_ini + l_dev + l_mid:
        return kc_mid
    if d <= l_ini + l_dev + l_mid + l_late:
        return kc_mid + (kc_end - kc_mid) * (d - l_ini - l_dev - l_mid) / l_late
    return kc_end


def fetch_power(zone):
    url = POWER_URL.format(lon=zone["lon"], lat=zone["lat"], start=SEASON[0], end=SEASON[1])
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    js = r.json()
    (RAW / f"power_z{zone['id']}.json").write_text(json.dumps(js), encoding="utf-8")
    par = js["properties"]["parameter"]
    df = pd.DataFrame(par)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999.0, float("nan")).interpolate()

    lat_rad = math.radians(zone["lat"])
    df["ET0"] = df.apply(fao56_et0, axis=1, args=(lat_rad, ELEV_M))
    sowing = pd.Timestamp("2024-04-15")
    df["DAS"] = (df.index - sowing).days
    df["Kc"] = df["DAS"].map(cotton_kc)
    df["ETc"] = df["Kc"] * df["ET0"]
    # effective rainfall: CROPWAT fixed-percentage method (80%)
    df["P_eff"] = 0.8 * df["PRECTOTCORR"]
    df.to_csv(DATA / f"weather_z{zone['id']}.csv")
    return df


def fetch_soilgrids(zone):
    url = SOILGRIDS_URL.format(lon=zone["lon"], lat=zone["lat"])
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    js = r.json()
    (RAW / f"soilgrids_z{zone['id']}.json").write_text(json.dumps(js), encoding="utf-8")
    out = {}
    for layer in js["properties"]["layers"]:
        name = layer["name"]
        dfac = layer["unit_measure"]["d_factor"]
        # thickness-weighted mean over 0-100 cm (root zone)
        tot_w = tot_v = 0.0
        for dep in layer["depths"]:
            v = dep["values"]["mean"]
            if v is None:
                continue
            top = dep["range"]["top_depth"]
            bot = dep["range"]["bottom_depth"]
            w = bot - top
            tot_w += w
            tot_v += w * v / dfac  # -> cm3/cm3 fraction... d_factor normalises
        out[name] = tot_v / tot_w if tot_w else None
    return out


def main():
    soil = {}
    for z in ZONES:
        print(f"zone {z['id']}: NASA POWER ...", flush=True)
        df = fetch_power(z)
        print(f"  {len(df)} days, mean ET0={df.ET0.mean():.2f} mm/d, "
              f"season P={df.PRECTOTCORR.sum():.1f} mm")
        print(f"zone {z['id']}: SoilGrids ...", flush=True)
        try:
            soil[z["id"]] = fetch_soilgrids(z)
            print(f"  {soil[z['id']]}")
        except Exception as e:  # SoilGrids rate-limits aggressively
            print(f"  FAILED: {e}")
            soil[z["id"]] = None
        time.sleep(2)

    (DATA / "soil.json").write_text(json.dumps(soil, indent=2), encoding="utf-8")
    (DATA / "site.json").write_text(json.dumps({
        "region": "Khorezm province, Uzbekistan (lower Amu Darya)",
        "zones": ZONES,
        "elevation_m": ELEV_M,
        "season": SEASON,
        "sowing_date": "2024-04-15",
        "crop": "cotton",
        "adjacency": [[1, 2], [2, 3]],
        "sources": {
            "weather": "NASA POWER daily point API (MERRA-2), community=AG",
            "soil": "ISRIC SoilGrids 2.0 REST API, wv0033/wv1500, 0-100cm weighted",
            "kc": "FAO-56 Allen et al. 1998, cotton, Tables 11-12",
            "capillary_rise": "Forkutsa et al. 2009 Irrig Sci 27, Khorezm measurements",
        },
    }, indent=2), encoding="utf-8")
    print("done.")


if __name__ == "__main__":
    main()
