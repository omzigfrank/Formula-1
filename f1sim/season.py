"""Every 2026 session that is not a Grand Prix or its qualifying, turned into evidence for the model:

  sprints            -> race pace, starts, retirements, safety cars, pit stops
  sprint qualifying  -> qualifying pace, sprint grids
  practice long runs -> race pace (every round, and this weekend's), tire wear
  pre-season testing -> race pace (long runs), heavily discounted by age

How much each source counts is not assumed: `validate.py` predicts every Grand Prix and qualifying session of
2026 from what came before it, with each source switched on at several weights, and stores the weights that
predicted best in data/validation.json. A source whose best weight is zero stays in the data but adds nothing."""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from . import data, openf1 as o

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION = os.path.join(ROOT, "data", "validation.json")
LONG_RUN_MIN = 6        # consecutive-pace laps that make a stint a long run
LONG_RUN_BAND = 1.03    # laps within 3% of the stint's quick laps (drops cool-down and traffic laps)
# weights used until validate.py has been run (relative to a Grand Prix = 1, same recency)
DEFAULT_WEIGHTS = dict(sprint=0.5, long_run=0.1, testing=0.1, sprint_quali=0.5, sprint_dnf=1.0)


def weights():
    if os.path.exists(VALIDATION):
        with open(VALIDATION) as f:
            return {**DEFAULT_WEIGHTS, **json.load(f).get("weights", {})}
    return dict(DEFAULT_WEIGHTS)


def sessions_2026(kinds):
    return [s for s in sorted(o.get("sessions", "year=2026"), key=lambda s: s["date_start"])
            if s["session_name"] in kinds and not s.get("is_cancelled")]


# ---- practice and testing long runs ---------------------------------------------------------------------
def long_run_laps(session_key):
    """Laps that belong to a long run: a stint with at least LONG_RUN_MIN laps at a steady pace."""
    laps = data.race_laps(session_key)
    if laps.empty:
        return laps
    d = laps[(laps["status"] == "GREEN") & ~laps["pit_out"] & laps["lap_duration"].notna()
             & laps["compound"].isin(data.DRY) & laps["stint"].notna()].copy()
    keep = []
    for (n, st), g in d.groupby(["driver_number", "stint"]):
        quick = g["lap_duration"].quantile(0.25)
        g = g[g["lap_duration"] <= quick * LONG_RUN_BAND]
        if len(g) >= LONG_RUN_MIN:
            keep.append(g.assign(run=f"{n}-{int(st)}"))
    return pd.concat(keep) if keep else d.iloc[0:0].assign(run=[])


def _lstsq(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    keep = np.abs(resid) < 2.5 * np.std(resid) if len(y) > 20 else np.ones(len(y), bool)
    beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    return beta, keep


_LR = {}


def long_run_fit(session_key, min_drivers=6):
    """Long-run pace of each driver in one practice or test session.

    Returns dict(delta={driver: % off the field median}, slope={compound: s per lap of tire age, fuel burn
    included}, comp_laps, laps, runs, run_laps) or None when too few cars did a long run. Fuel loads are
    unknown, which is why this source is noisy and its weight is fitted rather than assumed."""
    if session_key in _LR:
        return _LR[session_key]
    out = None
    d = long_run_laps(session_key)
    if not d.empty and d["driver_number"].nunique() >= min_drivers:
        comps = [c for c in data.DRY if (d["compound"] == c).sum() >= 12]
        d = d[d["compound"].isin(comps)].copy()
        if d["driver_number"].nunique() >= min_drivers and comps:
            y = d["lap_duration"].to_numpy(float)
            # tire wear: slope inside each run (run intercepts absorb fuel load and driver)
            runs = sorted(d["run"].unique())
            Xr = [(d["run"] == r).to_numpy(float) for r in runs] + [np.where(d["compound"] == c, d["tyre_age"], 0.0).astype(float) for c in comps]
            b, _ = _lstsq(np.column_stack(Xr), y)
            slope = {c: float(v) for c, v in zip(comps, b[len(runs):])}
            # pace at a common tire age
            age0 = float(d["tyre_age"].median())
            d["adj"] = y - np.array([slope[c] for c in d["compound"]]) * (d["tyre_age"].to_numpy(float) - age0)
            # compound differences: measured inside drivers who ran both; a compound with fewer than three such
            # drivers cannot be separated from who drove it and is left out of the pace comparison
            base = max(comps, key=lambda c: (d["compound"] == c).sum())
            per = d.groupby(["driver_number", "compound"])["adj"].agg(["median", "size"])
            offset = {base: 0.0}
            team = {x["driver_number"]: x["team_name"] for x in o.get("drivers", f"session_key={session_key}")}
            ok = lambda n, c: (n, c) in per.index and per.loc[(n, c), "size"] >= 4
            nums = list(d["driver_number"].unique())
            for c in comps:
                if c == base:
                    continue
                # the same driver on both compounds, or one car of a team on each
                diffs = [per.loc[(n, c), "median"] - per.loc[(n, base), "median"] for n in nums if ok(n, c) and ok(n, base)]
                diffs += [per.loc[(a, c), "median"] - per.loc[(b_, base), "median"] for a in nums for b_ in nums
                          if a != b_ and team.get(a) and team.get(a) == team.get(b_) and ok(a, c) and not ok(a, base) and ok(b_, base) and not ok(b_, c)]
                if len(diffs) >= 3:
                    offset[c] = float(np.median(diffs))
            dd = d[d["compound"].isin(offset)].copy()
            dd["adj"] -= dd["compound"].map(offset)
            g = dd.groupby("driver_number")["adj"].agg(["median", "size"])
            g = g[g["size"] >= LONG_RUN_MIN]
            if len(g) >= min_drivers:
                ref = float(g["median"].median())
                out = dict(delta={int(n): float((v - ref) / ref * 100) for n, v in g["median"].items()}, slope=slope, ref=ref,
                           comp_laps={c: int((d["compound"] == c).sum()) for c in comps}, offset=offset,
                           laps=int(len(d)), runs=len(runs), run_laps={int(n): int(v) for n, v in g["size"].items()})
    _LR[session_key] = out
    return out


def sprint_delta(laps, min_laps=6):
    """Each driver's pace in a sprint, % off the field median. One stint, so tire wear and fuel burn share one
    slope and compound choice stays part of the driver's pace."""
    d = data.clean_laps(laps)
    if d.empty:
        return {}
    counts = d.groupby("driver_number").size()
    d = d[d["driver_number"].isin(counts[counts >= min_laps].index)]
    drivers = sorted(d["driver_number"].unique())
    if len(drivers) < 8:
        return {}
    X = np.column_stack([(d["driver_number"] == n).to_numpy(float) for n in drivers]
                        + [d["lap_number"].to_numpy(float) - float(d["lap_number"].median())])
    b, _ = _lstsq(X, d["lap_duration"].to_numpy(float))
    eff = dict(zip(drivers, b[:len(drivers)]))
    ref = float(np.median(list(eff.values())))
    return {int(n): float((v - ref) / ref * 100) for n, v in eff.items()}


def weekend_long_runs(kinds=("Practice 1", "Practice 2", "Practice 3")):
    """meeting_key -> the long runs of one weekend's practice sessions combined: delta (% off the field median,
    weighted by laps), slope {compound: (s per lap, laps)}, ref (s), teams."""
    out = {}
    for s in sessions_2026(kinds):
        if not o.get("laps", f"session_key={s['session_key']}"):
            continue
        f = long_run_fit(s["session_key"])
        if not f:
            continue
        w = out.setdefault(s["meeting_key"], dict(_d=defaultdict(list), _s=defaultdict(list), _ref=[], teams={}, sessions=[]))
        for n, v in f["delta"].items():
            w["_d"][n].append((v, f["run_laps"][n]))
        for c, v in f["slope"].items():
            w["_s"][c].append((v, f["comp_laps"][c]))
        w["_ref"].append((f["ref"], f["laps"]))
        w["teams"].update({d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")})
        w["sessions"].append(s["session_name"])
    wavg = lambda v: float(sum(a * b for a, b in v) / sum(b for _, b in v))
    for w in out.values():
        w["delta"] = {n: wavg(v) for n, v in w.pop("_d").items()}
        w["slope"] = {c: (wavg(v), int(sum(b for _, b in v))) for c, v in w.pop("_s").items()}
        w["ref"] = wavg(w.pop("_ref"))
    return out


def practice_long_runs(exclude_circuit=None):
    """Long-run fits of every 2026 practice session and test day, in date order."""
    out = []
    for s in sessions_2026(("Practice 1", "Practice 2", "Practice 3", "Day 1", "Day 2", "Day 3")):
        if exclude_circuit is not None and s["circuit_key"] == exclude_circuit and s["session_name"].startswith("Practice"):
            continue
        if not o.get("laps", f"session_key={s['session_key']}"):
            continue
        f = long_run_fit(s["session_key"])
        if f:
            teams = {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
            out.append(dict(session=s, fit=f, teams=teams, testing=s["session_name"].startswith("Day")))
    return out


def align(delta, prior, min_overlap=4):
    """Long runs are set by part of the field, so "the field median" of a session is the median of whoever
    ran. Shift a session's deltas so that, for the drivers in it, they sit level with what is already known
    of those drivers (prior: driver -> pace %)."""
    both = [n for n in delta if n in prior]
    if len(both) < min_overlap:
        return dict(delta)
    off = float(np.median([delta[n] - prior[n] for n in both]))
    return {n: v - off for n, v in delta.items()}


# ---- sprint qualifying -----------------------------------------------------------------------------------
def quali_gaps(session_key):
    """driver -> % gap to the best lap of the last segment that driver ran (same measure as model.py uses)."""
    out = {}
    for x in o.get("session_result", f"session_key={session_key}"):
        dur, gap = x.get("duration"), x.get("gap_to_leader")
        if not isinstance(dur, list) or not isinstance(gap, list):
            continue
        seg = [(t, g) for t, g in zip(dur, gap) if isinstance(t, (int, float)) and isinstance(g, (int, float))]
        if seg and seg[-1][0] - seg[-1][1] > 0:
            out[x["driver_number"]] = seg[-1][1] / (seg[-1][0] - seg[-1][1]) * 100
    return out


def grid_of(session_key):
    grid = o.get("starting_grid", f"session_key={session_key}")
    if grid:
        return {g["driver_number"]: g["position"] for g in grid if g.get("position")}
    return {x["driver_number"]: x["position"] for x in o.get("session_result", f"session_key={session_key}") if x.get("position")}


# ---- the estimator shared by the model and its walk-forward test ---------------------------------------------
def wmedian(x, w):
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return float(x[i][np.searchsorted(c, 0.5)])


def robust_mean(vals, w, clip):
    """Weighted mean after clipping to the weighted median +/- clip."""
    x, w = np.asarray(vals, float), np.asarray(w, float)
    med = wmedian(x, w)
    xc = np.clip(x, med - clip, med + clip)
    return float((xc * w).sum() / w.sum()), float(w.sum())


def estimate(obs, team_obs, entry_team, clip, k=1.5, default=0.0):
    """obs: driver -> [(value, weight)], team_obs: team -> [(value, weight)], entry_team: driver -> team.
    Driver level shrunk towards the team level by k units of weight."""
    tm = {t: robust_mean([v for v, _ in ob], [w for _, w in ob], clip)[0] for t, ob in team_obs.items() if t and sum(w for _, w in ob) > 0}
    out = {}
    for n, team in entry_team.items():
        ob = [(v, w) for v, w in obs.get(n, []) if w > 0]
        base = tm.get(team, default)
        if ob:
            mu, ws = robust_mean([v for v, _ in ob], [w for _, w in ob], clip)
            out[n] = (mu * ws + base * k) / (ws + k)
        else:
            out[n] = base
    return out
