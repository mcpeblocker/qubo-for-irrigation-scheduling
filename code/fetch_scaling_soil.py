"""Fetch SoilGrids 2.0 soil-water constants at additional field
coordinates for the classical scaling study (zones 4..24).

Zones 1-3 keep their original coordinates/data.
Extra zones continue the field transect from Urgench toward Khiva along the
Shavat canal corridor -- irrigated cotton land throughout -- at ~1.6 km
spacing.  SoilGrids returns masked (null) pixels on canals/settlements, so
each site retries a ring of nudged coordinates (+-0.005..0.02 deg) until a
data pixel is found; the coordinate that worked is recorded in the raw
snapshot and in data/soil_scaling.json.

Weather: all sites fall within 1-2 MERRA-2 cells whose forcing is
indistinguishable at this scale (the three original zones already share one
cell); scaling instances reuse the zone-1 forcing for all new zones, so
zone heterogeneity comes from soil, exactly as in the base instances.

Output: data/soil_scaling.json  {zone_id: {"wv0033":.., "wv1500":..,
        "lat":.., "lon":.., "nudged": bool, "synthetic": false}}
        data/raw/soilgrids_z{4..24}.json raw API responses.
"""
import json
import pathlib
import sys
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)

SOILGRIDS_URL = (
    "https://rest.isric.org/soilgrids/v2.0/properties/query"
    "?lon={lon}&lat={lat}&property=wv0033&property=wv1500"
    "&depth=0-5cm&depth=5-15cm&depth=15-30cm&depth=30-60cm&depth=60-100cm"
    "&value=mean"
)

# transect: zones 4..24 march SW from zone 1 (41.55, 60.60) toward Khiva
# (41.38, 60.36), ~0.008 deg lat / 0.014 deg lon (~1.6 km) per step
BASE = (41.55, 60.60)
STEP = (-0.008, -0.014)
N_ZONES = 24

# nudge ring, tried in order (memory: masked pixels need +-0.005-0.02 deg)
NUDGES = [(0.0, 0.0), (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005),
          (0.008, 0.008), (-0.008, -0.008), (0.008, -0.008), (-0.008, 0.008),
          (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015),
          (0.02, 0.02), (-0.02, -0.02)]


def weighted_means(js):
    """Thickness-weighted 0-100 cm means, as in fetch_data.fetch_soilgrids.
    Returns None if any property has no data pixels at this location."""
    out = {}
    for layer in js["properties"]["layers"]:
        name = layer["name"]
        dfac = layer["unit_measure"]["d_factor"]
        tot_w = tot_v = 0.0
        for dep in layer["depths"]:
            v = dep["values"]["mean"]
            if v is None:
                continue
            w = dep["range"]["bottom_depth"] - dep["range"]["top_depth"]
            tot_w += w
            tot_v += w * v / dfac
        if tot_w == 0:
            return None
        out[name] = tot_v / tot_w
    return out


def fetch_site(zid, lat0, lon0):
    for dlat, dlon in NUDGES:
        lat, lon = round(lat0 + dlat, 4), round(lon0 + dlon, 4)
        try:
            r = requests.get(SOILGRIDS_URL.format(lon=lon, lat=lat), timeout=120)
            if r.status_code == 429:
                print(f"  z{zid}: rate-limited, sleeping 30 s", flush=True)
                time.sleep(30)
                r = requests.get(SOILGRIDS_URL.format(lon=lon, lat=lat), timeout=120)
            r.raise_for_status()
            js = r.json()
        except Exception as e:
            print(f"  z{zid} ({lat},{lon}): request failed: {e}", flush=True)
            time.sleep(5)
            continue
        vals = weighted_means(js)
        if vals is not None and vals.get("wv0033") and vals.get("wv1500"):
            (RAW / f"soilgrids_z{zid}.json").write_text(json.dumps(js),
                                                        encoding="utf-8")
            return {**vals, "lat": lat, "lon": lon,
                    "nudged": (dlat, dlon) != (0.0, 0.0), "synthetic": False}
        print(f"  z{zid} ({lat},{lon}): masked pixel, nudging", flush=True)
        time.sleep(3)
    return None


def main():
    path = DATA / "soil_scaling.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    # zones 1-3: copy from the original fetch (real, already on disk)
    orig = json.loads((DATA / "soil.json").read_text())
    site = json.loads((DATA / "site.json").read_text())
    for z in site["zones"]:
        out[str(z["id"])] = {**orig[str(z["id"])], "lat": z["lat"], "lon": z["lon"],
                             "nudged": False, "synthetic": False}
    for zid in range(4, N_ZONES + 1):
        if str(zid) in out:
            continue
        j = zid - 1  # steps from zone 1
        lat0, lon0 = BASE[0] + STEP[0] * j, BASE[1] + STEP[1] * j
        print(f"zone {zid} @ ({lat0:.3f},{lon0:.3f}) ...", flush=True)
        res = fetch_site(zid, lat0, lon0)
        if res is None:
            print(f"  z{zid}: NO DATA after all nudges -> synthetic fallback "
                  f"needed", flush=True)
            out[str(zid)] = {"lat": lat0, "lon": lon0, "synthetic": True}
        else:
            print(f"  z{zid}: wv0033={res['wv0033']:.2f} "
                  f"wv1500={res['wv1500']:.2f} nudged={res['nudged']}", flush=True)
            out[str(zid)] = res
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        time.sleep(3)
    n_real = sum(1 for v in out.values() if not v.get("synthetic"))
    print(f"done: {n_real}/{len(out)} zones with real SoilGrids data")


if __name__ == "__main__":
    main()
