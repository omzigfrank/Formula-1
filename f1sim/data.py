"""Turn cached OpenF1 responses into tidy per-lap tables."""
from datetime import datetime

import numpy as np
import pandas as pd

from . import openf1 as o

DRY = ("SOFT", "MEDIUM", "HARD")


def _ts(s):
    return datetime.fromisoformat(s).timestamp() if isinstance(s, str) and s else np.nan


def neutralisations(session_key):
    """Safety car / VSC / red-flag periods of a race, from race-control messages.

    Returns a list of dicts: kind (SC|VSC|RED), t0, t1 (epoch seconds), lap0, lap1."""
    rc = sorted(o.get("race_control", f"session_key={session_key}"), key=lambda m: m["date"])
    out, open_ = [], {}
    chequered = None
    for m in rc:
        msg, t, lap = (m.get("message") or "").upper(), _ts(m["date"]), m.get("lap_number")
        if m.get("flag") == "CHEQUERED" and chequered is None:
            chequered = t
        if chequered is not None:
            continue
        if "VSC DEPLOYED" in msg or "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            open_.setdefault("VSC", (t, lap))
        elif "VSC ENDING" in msg or "VIRTUAL SAFETY CAR ENDING" in msg:
            if "VSC" in open_:
                t0, l0 = open_.pop("VSC")
                out.append(dict(kind="VSC", t0=t0, t1=t + 10, lap0=l0, lap1=lap))
        elif "SAFETY CAR DEPLOYED" in msg:
            if "VSC" in open_:  # VSC upgraded to a full safety car
                t0, l0 = open_.pop("VSC")
                out.append(dict(kind="VSC", t0=t0, t1=t, lap0=l0, lap1=lap))
            open_.setdefault("SC", (t, lap))
        elif "SAFETY CAR IN THIS LAP" in msg:
            if "SC" in open_:
                t0, l0 = open_.pop("SC")
                out.append(dict(kind="SC", t0=t0, t1=t + 100, lap0=l0, lap1=lap))
        elif m.get("flag") == "RED" or "RED FLAG" in msg:
            for k in ("SC", "VSC"):
                if k in open_:
                    t0, l0 = open_.pop(k)
                    out.append(dict(kind=k, t0=t0, t1=t, lap0=l0, lap1=lap))
            open_.setdefault("RED", (t, lap))
        elif "RED" in open_ and (m.get("flag") == "GREEN" or "RESUME" in msg or "STANDING START" in msg
                                 or "ROLLING START" in msg or "SAFETY CAR IN THIS LAP" in msg):
            if "WILL RESUME" in msg or "RESUMPTION" in msg:
                continue
            t0, l0 = open_.pop("RED")
            out.append(dict(kind="RED", t0=t0, t1=t + 120, lap0=l0, lap1=lap))
    for k, (t0, l0) in open_.items():  # still open at the flag (race finished under SC / red flag)
        out.append(dict(kind=k, t0=t0, t1=(chequered or t0) + 1, lap0=l0, lap1=None, to_flag=True))
    return sorted(out, key=lambda e: e["t0"])


def race_laps(session_key):
    """One row per driver lap with compound, tyre age, pit flags and neutralisation status."""
    laps = pd.DataFrame(o.get("laps", f"session_key={session_key}"))
    if laps.empty:
        return laps
    laps = laps[["driver_number", "lap_number", "date_start", "lap_duration", "is_pit_out_lap",
                 "duration_sector_1", "duration_sector_2", "duration_sector_3"]].copy()
    laps["t0"] = laps["date_start"].map(_ts)
    stints = o.get("stints", f"session_key={session_key}")
    comp, age, pit_in, stint_no = {}, {}, set(), {}
    last_stint = {}
    for s in stints:
        last_stint[s["driver_number"]] = max(last_stint.get(s["driver_number"], 0), s["stint_number"])
    for s in stints:
        if s["lap_start"] is None or s["lap_end"] is None:
            continue
        d = s["driver_number"]
        for lap in range(s["lap_start"], s["lap_end"] + 1):
            comp[(d, lap)] = s["compound"]
            age[(d, lap)] = (s["tyre_age_at_start"] or 0) + lap - s["lap_start"]
            stint_no[(d, lap)] = s["stint_number"]
        if s["stint_number"] < last_stint[d]:
            pit_in.add((d, s["lap_end"]))
    key = list(zip(laps["driver_number"], laps["lap_number"]))
    laps["compound"] = [comp.get(k) for k in key]
    laps["tyre_age"] = [age.get(k, np.nan) for k in key]
    laps["stint"] = [stint_no.get(k, np.nan) for k in key]
    laps["pit_in"] = [k in pit_in for k in key]
    laps["pit_out"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    neut = neutralisations(session_key)
    status = np.array(["GREEN"] * len(laps), dtype=object)
    t0 = laps["t0"].to_numpy()
    t1 = t0 + laps["lap_duration"].fillna(120).to_numpy()
    for e in neut:
        hit = (t1 > e["t0"]) & (t0 < e["t1"])
        status[hit] = e["kind"]
    laps["status"] = status
    return laps


def clean_laps(laps):
    """Green-flag racing laps on dry tyres: no lap 1, no in/out laps, no outliers."""
    d = laps[(laps["status"] == "GREEN") & (laps["lap_number"] > 1) & ~laps["pit_in"] & ~laps["pit_out"]
             & laps["lap_duration"].notna() & laps["compound"].isin(DRY)].copy()
    if d.empty:
        return d
    med = d.groupby("driver_number")["lap_duration"].transform("median")
    return d[d["lap_duration"] < med * 1.05]


def fit_race(laps, min_laps=8):
    """Per-race least squares: lap = driver + fuel*lap_number + compound offset + compound deg*age.

    Returns dict with driver effects (seconds, at lap 0 on a new MEDIUM-equivalent baseline),
    fuel slope (s/lap), compound offsets and degradation slopes (s/lap of tyre age)."""
    d = clean_laps(laps)
    if d.empty:
        return None
    counts = d.groupby("driver_number").size()
    d = d[d["driver_number"].isin(counts[counts >= min_laps].index)]
    drivers = sorted(d["driver_number"].unique())
    comps = [c for c in DRY if (d["compound"] == c).sum() >= 30]
    d = d[d["compound"].isin(comps)]
    if len(drivers) < 8 or len(comps) < 1 or len(d) < 200:
        return None
    base = "MEDIUM" if "MEDIUM" in comps else comps[0]
    cols, X = [], []
    for dr in drivers:
        cols.append(("driver", dr)); X.append((d["driver_number"] == dr).to_numpy(float))
    cols.append(("fuel", None)); X.append(d["lap_number"].to_numpy(float))
    for c in comps:
        if c != base:
            cols.append(("offset", c)); X.append((d["compound"] == c).to_numpy(float))
        cols.append(("deg", c)); X.append(np.where(d["compound"] == c, d["tyre_age"], 0.0).astype(float))
    X = np.column_stack(X)
    y = d["lap_duration"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    # one robust re-fit without the worst residuals (traffic, mistakes)
    keep = np.abs(resid) < 2.5 * np.std(resid)
    beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    resid = y[keep] - X[keep] @ beta
    out = dict(driver={}, fuel=None, offset={base: 0.0}, deg={}, base=base, n=int(keep.sum()),
               sigma=float(np.std(resid)), total_laps=int(laps["lap_number"].max()))
    for (kind, k), b in zip(cols, beta):
        if kind == "driver":
            out["driver"][int(k)] = float(b)
        elif kind == "fuel":
            out["fuel"] = float(b)
        else:
            out[kind][k] = float(b)
    dd = d[keep]
    out["driver_sigma"] = {int(k): float(v) for k, v in pd.Series(resid).groupby(dd["driver_number"].to_numpy()).std().items()}
    return out


def pass_rate(laps):
    """On-track position swaps per green racing lap (pit in/out laps and neutralised laps excluded)."""
    d = laps.dropna(subset=["t0", "lap_duration"]).copy()
    d["t1"] = d["t0"] + d["lap_duration"]
    by_lap = {k: g.set_index("driver_number") for k, g in d.groupby("lap_number")}
    swaps = n_laps = 0
    for lap in sorted(by_lap):
        if lap < 3 or lap - 1 not in by_lap:
            continue
        a, b = by_lap[lap - 1], by_lap[lap]
        if (b["status"] != "GREEN").any() or (a["status"] != "GREEN").any():
            continue
        ok = [n for n in b.index if n in a.index and not b.loc[n, "pit_in"] and not b.loc[n, "pit_out"]
              and not a.loc[n, "pit_in"] and not a.loc[n, "pit_out"]]
        if len(ok) < 6:
            continue
        ta, tb = a.loc[ok, "t1"].to_numpy(), b.loc[ok, "t1"].to_numpy()
        order = np.argsort(ta)
        tb = tb[order]
        swaps += int(sum((tb[i] > tb[i + 1:]).sum() for i in range(len(tb) - 1)))
        n_laps += 1
    return swaps / n_laps if n_laps else None, n_laps
