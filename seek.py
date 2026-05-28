#!/usr/bin/env python3
"""
wigle_geolocate.py — SSID-only geolocation by co-occurrence.

Given a list of WiFi SSIDs seen at one spot (e.g. an OSINT screenshot of a
phone's network list), produce a probability-ranked list of candidate
locations.

Method (the pipeline we designed):
  1. For each SSID, ask WiGLE how many distinct networks worldwide share that
     name -> n_s. This is the global hit count, used for IDF weighting
     w_s = log(N / n_s). Common names (Dunkin' Donuts Guest) get ~0 weight
     automatically; rare names (Infusion2560) dominate.
  2. Download ALL coordinates for the RARE SSIDs (few of them) -> seeds.
  3. Cluster the seeds into candidate regions.
  4. For every region, bounding-box query each SSID near it to collect local
     access-point coordinates (cheap, targeted, cache-friendly).
  5. Score each region with a noisy-OR co-occurrence KDE:
         f_s(x) = 1 - prod_i (1 - K(d_i)),   K(d) = exp(-d^2 / 2 sigma^2)
         S(x)   = sum_s w_s * f_s(x)
     Saturating within an SSID (noisy-OR) kills the amplification trap, so
     5000 Dunkins at one place count once, not 5000 times.
  6. Mean-shift refine each region to the local density mode, dedupe, rank.

Run a synthetic self-test with no API key:
    python wigle_geolocate.py --demo

Real run (needs a free WiGLE account -> API token):
    export WIGLE_API_NAME=...      # "API Name" from wigle.net/account
    export WIGLE_API_TOKEN=...     # "API Token"
    python wigle_geolocate.py --ssids "ATTj45TkcI" "Infusion2560" ...
"""

import argparse
import base64
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError:
    requests = None  # only needed for real (non-demo) runs

WIGLE_URL = "https://api.wigle.net/api/v2/network/search"
EARTH_R = 6_371_000.0  # metres
CACHE_DIR = Path.home() / ".cache" / "wigle_geolocate"


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Scalars or numpy arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------- #
# WiGLE API layer (with on-disk cache so re-runs don't burn quota)
# --------------------------------------------------------------------------- #
def make_session(api_name, api_token):
    if requests is None:
        raise RuntimeError("`requests` not installed; use --demo or pip install requests")
    s = requests.Session()
    s.auth = (api_name, api_token)
    s.headers.update({"Accept": "application/json"})
    return s


def _cache_key(params):
    raw = json.dumps(params, sort_keys=True).encode()
    return base64.urlsafe_b64encode(raw).decode()[:120] + ".json"


def wigle_search(session, ssid, bbox=None, max_pages=10, sleep=1.0, use_cache=True):
    """
    Query WiGLE for one SSID (exact match), optionally inside a bbox
    (lat_min, lat_max, lon_min, lon_max).

    Returns (total_results:int, points:list[(lat,lon,netid)]).
    total_results is the GLOBAL count for that SSID regardless of bbox when
    bbox is None; it's what we use for IDF weighting.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    base = {"ssid": ssid}
    if bbox:
        base.update({
            "latrange1": bbox[0], "latrange2": bbox[1],
            "longrange1": bbox[2], "longrange2": bbox[3],
        })

    points, total = [], None
    search_after = None
    for _ in range(max_pages):
        params = dict(base)
        if search_after is not None:
            params["searchAfter"] = search_after

        ck = CACHE_DIR / _cache_key(params)
        if use_cache and ck.exists():
            data = json.loads(ck.read_text())
        else:
            data = _request_with_backoff(session, params)
            if use_cache:
                ck.write_text(json.dumps(data))
            time.sleep(sleep)  # be polite to the rate limiter

        if not data.get("success", True):
            raise RuntimeError(f"WiGLE error for {ssid!r}: {data.get('message')}")

        if total is None:
            total = int(data.get("totalResults", 0))

        for r in data.get("results", []) or []:
            lat, lon = r.get("trilat"), r.get("trilong")
            if lat is None or lon is None:
                continue
            points.append((float(lat), float(lon), r.get("netid")))

        search_after = data.get("search_after") or data.get("searchAfter")
        if not search_after or not data.get("results"):
            break

    return (total or 0), points


def _request_with_backoff(session, params, retries=4):
    for attempt in range(retries):
        resp = session.get(WIGLE_URL, params=params, timeout=30)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 10)) * (attempt + 1)
            print(f"  rate limited, sleeping {wait}s...", file=sys.stderr)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("WiGLE: too many rate-limit retries")


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def kernel(dist_m, sigma):
    return np.exp(-(dist_m ** 2) / (2.0 * sigma ** 2))


def noisy_or_field(lat, lon, pts, sigma):
    """f_s = 1 - prod_i (1 - K(d_i)). Saturates at 1; ~ max_i K(d_i)."""
    if len(pts) == 0:
        return 0.0
    arr = np.asarray(pts, dtype=float)
    d = haversine_m(lat, lon, arr[:, 0], arr[:, 1])
    k = np.clip(kernel(d, sigma), 0.0, 1.0 - 1e-12)
    return float(1.0 - np.prod(1.0 - k))


def score_point(lat, lon, ssid_pts, weights, sigma):
    """S(x) = sum_s w_s f_s(x), plus the per-SSID field for diagnostics."""
    total, fields = 0.0, {}
    for s, pts in ssid_pts.items():
        f = noisy_or_field(lat, lon, pts, sigma)
        fields[s] = f
        total += weights[s] * f
    return total, fields


def mean_shift(lat, lon, flat_pts, flat_w, sigma, max_iter=100, tol=1e-7):
    """
    Weighted Gaussian mean-shift to climb to the local density mode.
    flat_pts: Nx2 (lat, lon); flat_w: per-point weight (= w_s of its SSID).
    """
    x = np.array([lat, lon], float)
    P = np.asarray(flat_pts, float)
    w = np.asarray(flat_w, float)
    for _ in range(max_iter):
        d = haversine_m(x[0], x[1], P[:, 0], P[:, 1])
        g = w * kernel(d, sigma)
        denom = g.sum()
        if denom <= 1e-300:
            break
        x_new = np.array([(g * P[:, 0]).sum() / denom,
                          (g * P[:, 1]).sum() / denom])
        if np.hypot(*(x_new - x)) < tol:
            x = x_new
            break
        x = x_new
    return float(x[0]), float(x[1])


# --------------------------------------------------------------------------- #
# Seeds / regions
# --------------------------------------------------------------------------- #
def cluster_seeds(seed_pts, radius_m):
    """Greedy spatial clustering -> one representative point per cluster."""
    reps = []
    for lat, lon in seed_pts:
        for i, (rlat, rlon) in enumerate(reps):
            if haversine_m(lat, lon, rlat, rlon) < radius_m:
                break
        else:
            reps.append((lat, lon))
    return reps


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def geolocate(ssid_to_total, ssid_to_pts, sigma, rare_threshold,
              world_n=None, top_k=10, max_regions=40,
              unique_threshold=5, min_support=1, field_thresh=0.05,
              rarity_boost=0.0):
    """
    ssid_to_total: {ssid: global hit count n_s}
    ssid_to_pts:   {ssid: [(lat,lon,netid), ...]} collected coordinates

    Curation knobs:
      unique_threshold : n_s <= this -> a "near-unique" network. A candidate
                         anchored by one is ALWAYS kept, even as a singleton,
                         because a globally near-unique SSID pins a location on
                         its own (the lone-signal case in sparse/remote areas).
      min_support      : minimum distinct supporting SSIDs to keep a candidate,
                         UNLESS it has a near-unique anchor. Set 2 to kill the
                         common-singleton noise tail without losing unique hits.
      field_thresh     : minimum per-SSID field f_s to count as "supporting".
      rarity_boost     : optional extra weight B/n_s, sharpening the low end
                         where log() flattens (0 = pure IDF, off by default).
    Returns (ranked list of dicts, weights, rare-seed list).
    """
    # IDF weights. N = an estimate of total distinct networks (WiGLE ~ 1.3e9).
    N = world_n or 1.3e9
    weights = {}
    for s, n in ssid_to_total.items():
        n = max(n, 1)
        weights[s] = max(math.log(N / n) + rarity_boost / n, 1e-6)

    # strip netid for scoring; keep (lat, lon)
    pts_xy = {s: [(p[0], p[1]) for p in v] for s, v in ssid_to_pts.items()}

    # seeds: every AP of every RARE network
    seeds = []
    rare = [s for s, n in ssid_to_total.items() if 0 < n <= rare_threshold]
    if not rare:  # fallback: rarest available SSID with any points
        avail = [(s, n) for s, n in ssid_to_total.items() if pts_xy.get(s)]
        if avail:
            rare = [min(avail, key=lambda t: t[1])[0]]
    for s in rare:
        seeds.extend(pts_xy.get(s, []))

    if not seeds:
        return [], weights, rare

    regions = cluster_seeds(seeds, radius_m=2 * sigma)[:max_regions]

    # flat point cloud (all SSIDs) for mean-shift, weighted by w_s
    flat_pts, flat_w = [], []
    for s, pts in pts_xy.items():
        for ll in pts:
            flat_pts.append(ll)
            flat_w.append(weights[s])

    results = []
    for rlat, rlon in regions:
        mlat, mlon = mean_shift(rlat, rlon, flat_pts, flat_w, sigma)
        S, fields = score_point(mlat, mlon, pts_xy, weights, sigma)

        # which SSIDs actually back this candidate, and how rare are they
        supporters = [s for s, f in fields.items() if f > field_thresh]
        rarest_n = min((ssid_to_total[s] for s in supporters), default=None)
        has_unique = any(ssid_to_total[s] <= unique_threshold for s in supporters)
        results.append({
            "lat": mlat, "lon": mlon, "score": S, "fields": fields,
            "supporters": supporters, "n_supporters": len(supporters),
            "rarest_n": rarest_n, "has_unique": has_unique,
            "local_density": None,  # filled later if --probe-density
        })

    # dedupe modes that converged together, keep best
    deduped = []
    for r in sorted(results, key=lambda r: -r["score"]):
        if all(haversine_m(r["lat"], r["lon"], d["lat"], d["lon"]) > sigma
               for d in deduped):
            deduped.append(r)

    # rarity-aware keep filter: thin candidates are dropped UNLESS anchored by
    # a near-unique network (those are the remote/sparse lone-signal hits to keep)
    kept = [r for r in deduped
            if r["n_supporters"] >= min_support or r["has_unique"]]
    return kept[:top_k], weights, rare


# --------------------------------------------------------------------------- #
# Real run: collect data from WiGLE
# --------------------------------------------------------------------------- #
def collect_from_wigle(session, ssids, sigma, rare_threshold,
                       max_pages, bbox_pad_m=1500):
    # Phase 1: global counts (1 page each) + seed download for rare ones
    ssid_to_total, ssid_to_pts = {}, {s: [] for s in ssids}
    print("Phase 1: global counts...", file=sys.stderr)
    for s in ssids:
        total, pts = wigle_search(session, s, max_pages=1)
        ssid_to_total[s] = total
        print(f"  {s!r:35s} n_s={total}", file=sys.stderr)

    rare = [s for s in ssids if 0 < ssid_to_total[s] <= rare_threshold]
    print(f"Phase 2: downloading rare seeds {rare}", file=sys.stderr)
    for s in rare:
        _, pts = wigle_search(session, s, max_pages=max_pages)
        ssid_to_pts[s] = pts

    # candidate regions from rare seeds
    seeds = [(p[0], p[1]) for s in rare for p in ssid_to_pts[s]]
    if not seeds:
        print("No rare seeds found; falling back to rarest SSID download.",
              file=sys.stderr)
        rarest = min(ssids, key=lambda s: ssid_to_total[s] or 1e18)
        _, pts = wigle_search(session, rarest, max_pages=max_pages)
        ssid_to_pts[rarest] = pts
        seeds = [(p[0], p[1]) for p in pts]
    regions = cluster_seeds(seeds, radius_m=2 * sigma)

    # Phase 3: targeted bbox co-occurrence queries for every SSID per region
    print(f"Phase 3: bbox co-occurrence over {len(regions)} regions...",
          file=sys.stderr)
    dlat = bbox_pad_m / 111_320.0
    for (rlat, rlon) in regions:
        dlon = bbox_pad_m / (111_320.0 * max(math.cos(math.radians(rlat)), 1e-6))
        bbox = (rlat - dlat, rlat + dlat, rlon - dlon, rlon + dlon)
        for s in ssids:
            if s in rare:
                continue  # already have all of them
            _, pts = wigle_search(session, s, bbox=bbox, max_pages=2)
            ssid_to_pts[s].extend(pts)

    return ssid_to_total, ssid_to_pts


# --------------------------------------------------------------------------- #
# Demo data (no API): two real-ish clusters + global noise
# --------------------------------------------------------------------------- #
def demo_data():
    rng = np.random.default_rng(7)
    true = (42.3601, -71.0589)  # Boston-ish: the real location
    decoy = (40.7128, -74.0060)  # NYC: a plausible-but-wrong cluster

    def near(c, n, spread=0.0009):
        return [(c[0] + rng.normal(0, spread), c[1] + rng.normal(0, spread), f"id{i}")
                for i in range(n)]

    def scattered(n):  # nationwide noise for common SSIDs
        return [(rng.uniform(30, 47), rng.uniform(-122, -71), f"x{i}")
                for i in range(n)]

    ssid_to_pts = {
        # rare, co-located at the TRUE spot -> the locators
        "Infusion2560": near(true, 1) + [(42.3604, -71.0585, "iA")],
        "Infusion3430": near(true, 1) + [(42.3599, -71.0592, "iB")],
        # ISP gateways: a couple near true, some noise (decoy gets some too)
        "ATTj45TkcI":   near(true, 2) + near(decoy, 1) + scattered(20),
        "CBCI-8058":    near(true, 1) + scattered(30),
        "Xfinity Mobile": near(true, 1) + near(decoy, 2) + scattered(200),
        # the useless common one: thousands nationwide, a few at both clusters
        "Dunkin' Donuts Guest": near(true, 3) + near(decoy, 3) + scattered(400),
        # globally useless printer: random everywhere
        "HP-Print-39-Officejet 4630": scattered(150),
        # REMOTE LONE SIGNAL: a globally unique WISP, one hit, nothing else near
        "RuralWISP-Farm42": [(46.85912, -110.36245, "wisp1")],
    }
    ssid_to_total = {  # pretend these are WiGLE global counts
        "RuralWISP-Farm42": 1,
        "Infusion2560": 2, "Infusion3430": 2,
        "ATTj45TkcI": 23, "CBCI-8058": 31,
        "Xfinity Mobile": 203,
        "Dunkin' Donuts Guest": 406,
        "HP-Print-39-Officejet 4630": 150,
    }
    return ssid_to_total, ssid_to_pts, true


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def maps_link(lat, lon):
    return f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}"


def probe_density(session, ranked, pad_m=300):
    """Count total WiGLE networks near each candidate -> 'remote' vs 'dense'.
    One cheap 1-page bbox query per candidate (reads totalResults)."""
    dlat = pad_m / 111_320.0
    for r in ranked:
        dlon = pad_m / (111_320.0 * max(math.cos(math.radians(r["lat"])), 1e-6))
        bbox = (r["lat"] - dlat, r["lat"] + dlat, r["lon"] - dlon, r["lon"] + dlon)
        # empty ssid filter -> all networks in the box; SSID '%' via ssidlike
        params_total, _ = _bbox_total(session, bbox)
        r["local_density"] = params_total


def _bbox_total(session, bbox):
    """Helper: total networks in a bbox (ssidlike=% matches everything)."""
    ck = CACHE_DIR / _cache_key({"density": bbox})
    if ck.exists():
        data = json.loads(ck.read_text())
    else:
        data = _request_with_backoff(session, {
            "ssidlike": "%",
            "latrange1": bbox[0], "latrange2": bbox[1],
            "longrange1": bbox[2], "longrange2": bbox[3],
        })
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ck.write_text(json.dumps(data))
        time.sleep(1.0)
    return int(data.get("totalResults", 0)), data


def print_results(ranked, weights, rare):
    print("\nIDF weights (higher = more informative):")
    for s, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        tag = "  <- seed (rare)" if s in rare else ""
        print(f"  {w:6.2f}  {s}{tag}")

    if not ranked:
        print("\nNo candidate locations found.")
        return

    print(f"\nRanked candidate locations (top {len(ranked)}):")
    for i, r in enumerate(ranked, 1):
        top = sorted(r["fields"].items(), key=lambda kv: -kv[1])[:5]
        supp = ", ".join(f"{s}({f:.2f})" for s, f in top if f > 0.05)
        flags = []
        if r.get("has_unique"):
            flags.append(f"UNIQUE ANCHOR (rarest n_s={r['rarest_n']})")
        if r.get("local_density") is not None:
            kind = "remote/sparse" if r["local_density"] < 50 else "dense area"
            flags.append(f"{r['local_density']} nets nearby [{kind}]")
        flag_str = ("   [" + "; ".join(flags) + "]") if flags else ""
        print(f"\n  #{i}  score={r['score']:.3f}   "
              f"({r['lat']:.6f}, {r['lon']:.6f}){flag_str}")
        print(f"      {maps_link(r['lat'], r['lon'])}")
        print(f"      supported by ({r['n_supporters']}): {supp}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ssids", nargs="+", help="SSIDs observed at one location")
    ap.add_argument("--ssids-file", help="file with one SSID per line")
    ap.add_argument("--demo", action="store_true", help="run synthetic self-test")
    ap.add_argument("--sigma", type=float, default=150.0,
                    help="kernel bandwidth in metres (default 150)")
    ap.add_argument("--rare-threshold", type=int, default=100,
                    help="n_s <= this counts as a 'rare' locator SSID")
    ap.add_argument("--max-pages", type=int, default=10,
                    help="max WiGLE pages per query (100 results/page)")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--unique-threshold", type=int, default=5,
                    help="n_s <= this -> near-unique; such candidates are always "
                         "kept even as singletons (default 5)")
    ap.add_argument("--min-support", type=int, default=1,
                    help="min distinct supporting SSIDs to keep a candidate, "
                         "unless it has a unique anchor. Set 2 to drop the "
                         "common-singleton noise tail (default 1)")
    ap.add_argument("--rarity-boost", type=float, default=0.0,
                    help="extra weight B/n_s sharpening the rare end (default 0)")
    ap.add_argument("--probe-density", action="store_true",
                    help="probe local WiGLE coverage per candidate (flags "
                         "remote/sparse vs dense); costs 1 query per candidate")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if args.demo:
        ssid_to_total, ssid_to_pts, true = demo_data()
        ranked, weights, rare = geolocate(
            ssid_to_total, ssid_to_pts, args.sigma, args.rare_threshold,
            top_k=args.top_k, unique_threshold=args.unique_threshold,
            min_support=args.min_support, rarity_boost=args.rarity_boost)
        print_results(ranked, weights, rare)
        if ranked:
            err = haversine_m(true[0], true[1], ranked[0]["lat"], ranked[0]["lon"])
            print(f"\n[self-test] true location {true}, "
                  f"top guess off by {err:.0f} m "
                  f"({'PASS' if err < 300 else 'FAIL'})")
        return

    ssids = list(args.ssids or [])
    if args.ssids_file:
        ssids += [l.strip() for l in Path(args.ssids_file).read_text().splitlines()
                  if l.strip()]
    if not ssids:
        ap.error("provide --ssids, --ssids-file, or --demo")

    name = os.environ.get("WIGLE_API_NAME")
    token = os.environ.get("WIGLE_API_TOKEN")
    if not (name and token):
        ap.error("set WIGLE_API_NAME and WIGLE_API_TOKEN env vars "
                 "(free account at wigle.net/account)")

    session = make_session(name, token)
    if args.no_cache:
        global wigle_search
        _orig = wigle_search
        wigle_search = lambda *a, **k: _orig(*a, **{**k, "use_cache": False})

    ssid_to_total, ssid_to_pts = collect_from_wigle(
        session, ssids, args.sigma, args.rare_threshold, args.max_pages)
    ranked, weights, rare = geolocate(
        ssid_to_total, ssid_to_pts, args.sigma, args.rare_threshold,
        top_k=args.top_k, unique_threshold=args.unique_threshold,
        min_support=args.min_support, rarity_boost=args.rarity_boost)
    if args.probe_density and ranked:
        print("Probing local coverage...", file=sys.stderr)
        probe_density(session, ranked)
    print_results(ranked, weights, rare)


if __name__ == "__main__":
    main()
