"""Estimate every simulation input from 2026 season data (plus Yas Marina history) and write data/model.json."""
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from . import data, openf1 as o, track

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "model.json")
YAS = 70
HALF_LIFE_PACE = 5.0   # races: recency weighting of pace (in-season development under new rules)
HALF_LIFE_REL = 8.0    # races: recency weighting of reliability
NOW = datetime.now(timezone.utc).isoformat()


def _sessions(year):
    return sorted(o.get("sessions", f"year={year}"), key=lambda s: s["date_start"])


def _wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    return float((x * w).sum() / w.sum())


def _wmedian(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return float(x[i][np.searchsorted(c, 0.5)])


def completed_races(year, name="Race"):
    """Race sessions of a season that have lap data, in date order, with their fits."""
    out = []
    for s in _sessions(year):
        if s["session_name"] != name or s["date_start"] > NOW:
            continue
        laps = data.race_laps(s["session_key"])
        if laps.empty or laps["lap_number"].max() < 10:
            continue
        wet = laps["compound"].isin(["INTERMEDIATE", "WET"]).mean()
        res = o.get("session_result", f"session_key={s['session_key']}")
        cl = data.clean_laps(laps)
        ref_raw = float(cl.groupby("driver_number")["lap_duration"].median().median()) if len(cl) else None
        out.append(dict(session=s, laps=laps, wet=float(wet), fit=data.fit_race(laps) if wet < 0.10 else None,
                        result=res, ref_raw=ref_raw, neut=data.neutralisations(s["session_key"])))
    return out


def quali_for(meeting_key, sessions, name="Qualifying"):
    for s in sessions:
        if s["meeting_key"] == meeting_key and s["session_name"] == name:
            return s
    return None


def build(log=print):
    s26 = _sessions(2026)
    races = completed_races(2026)
    R = len(races)
    log(f"2026 Grands Prix with lap data: {R}")
    w_pace = [0.5 ** ((R - 1 - i) / HALF_LIFE_PACE) for i in range(R)]
    w_rel = [0.5 ** ((R - 1 - i) / HALF_LIFE_REL) for i in range(R)]

    # ---- entry list: drivers of the most recent race ---------------------------------------
    last = races[-1]["session"]
    entry = {d["driver_number"]: d for d in o.get("drivers", f"session_key={last['session_key']}")}
    team_of = {n: d["team_name"] for n, d in entry.items()}
    # driver -> team for every race (drivers moved / were replaced during the season)
    team_in_race = []
    for r in races:
        team_in_race.append({d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={r['session']['session_key']}")})

    # ---- race pace ---------------------------------------------------------------------------
    pace_obs = defaultdict(list)       # driver -> [(race idx, delta%)]
    team_obs = defaultdict(list)       # team -> [(race idx, mean delta% of its cars)]
    lap_sigma = defaultdict(list)
    fuel_pct, deg_pct, off_pct = [], defaultdict(list), defaultdict(list)
    for i, r in enumerate(races):
        f = r["fit"]
        if not f:
            continue
        ref = float(np.median(list(f["driver"].values())))
        r["ref_fit"] = ref
        per_team = defaultdict(list)
        for d, v in f["driver"].items():
            delta = (v - ref) / ref * 100
            pace_obs[d].append((i, delta))
            per_team[team_in_race[i].get(d)].append(delta)
            if d in f["driver_sigma"]:
                lap_sigma[d].append((i, f["driver_sigma"][d] / ref * 100))
        for t, v in per_team.items():
            team_obs[t].append((i, float(np.mean(v))))
        fuel_pct.append((i, f["fuel"] * f["total_laps"] / ref * 100))   # % of lap time gained over a race distance
        for c, v in f["deg"].items():
            deg_pct[c].append((i, v / ref * 100))
        for c, v in f["offset"].items():
            if c != f["base"] and f["base"] == "MEDIUM":
                off_pct[c].append((i, v / ref * 100))

    tails = {}   # bad-day outliers that the clipping below removes from the pace estimates; re-used by the simulator

    def robust_mean(obs, weights, clip=0.8, tail=None):
        idx = [i for i, _ in obs]
        x = np.array([v for _, v in obs]); w = np.array([weights[i] for i in idx])
        med = _wmedian(x, w)
        if tail:
            t = tails.setdefault(tail, dict(n=0, excess=[]))
            t["n"] += len(x)
            t["excess"] += [float(v - med - clip) for v in x if v > med + clip]
        x = np.clip(x, med - clip, med + clip)
        return _wmean(x, w), float(w.sum()), x, idx

    team_pace = {t: robust_mean(v, w_pace)[0] for t, v in team_obs.items() if t}
    drivers = {}
    resid = defaultdict(dict)  # race idx -> driver -> residual
    for n, d in entry.items():
        obs = pace_obs.get(n, [])
        tp = team_pace.get(team_of[n], 0.0)
        if obs:
            mu, wsum, x, idx = robust_mean(obs, w_pace, tail="race")
            # teammate-relative shrinkage for drivers with little data
            k = 1.5
            mu_s = (mu * wsum + tp * k) / (wsum + k)
            for i, xv in zip(idx, x):
                resid[i][n] = xv - mu
        else:
            mu_s, wsum = tp, 0.0
        ls = lap_sigma.get(n, [])
        drivers[n] = dict(number=n, name=d["full_name"], code=d["name_acronym"], team=d["team_name"],
                          colour="#" + (d["team_colour"] or "888888"), pace=mu_s, pace_races=len(obs),
                          lap_sigma=_wmedian([v for _, v in ls], [w_pace[i] for i, _ in ls]) if ls else None)
    # weekend-to-weekend variation split into team (car) and driver components
    s_list, d_list = [], []
    for i, rr in resid.items():
        by_team = defaultdict(list)
        for n, v in rr.items():
            by_team[team_in_race[i].get(n)].append(v)
        for t, v in by_team.items():
            if len(v) == 2:
                s_list.append((v[0] + v[1]) / 2); d_list.append((v[0] - v[1]) / 2)
    var_d = 2 * np.var(d_list)
    var_t = max(np.var(s_list) - np.var(d_list), 0.0)
    form = dict(team_sd=float(np.sqrt(var_t)), driver_sd=float(np.sqrt(var_d)))
    race_team_resid = {}
    for i, rr in resid.items():
        by_team = defaultdict(list)
        for n, v in rr.items():
            by_team[team_in_race[i].get(n)].append(v)
        for t, v in by_team.items():
            race_team_resid[(i, t)] = float(np.mean(v))
    med_sigma = float(np.median([d["lap_sigma"] for d in drivers.values() if d["lap_sigma"]]))
    for d in drivers.values():
        d["lap_sigma"] = d["lap_sigma"] or med_sigma

    # ---- qualifying pace --------------------------------------------------------------------
    q_obs = defaultdict(list)
    grids = {}
    for i, r in enumerate(races):
        q = quali_for(r["session"]["meeting_key"], s26)
        if not q:
            continue
        res = o.get("session_result", f"session_key={q['session_key']}")
        grid = o.get("starting_grid", f"session_key={q['session_key']}")
        if grid:
            grids[i] = {g["driver_number"]: g["position"] for g in grid if g.get("position")}
        elif res:
            grids[i] = {x["driver_number"]: x["position"] for x in res if x.get("position")}
        for x in res:
            dur, gap = x.get("duration"), x.get("gap_to_leader")
            if not isinstance(dur, list) or not isinstance(gap, list):
                continue
            seg = [(t, g) for t, g in zip(dur, gap) if isinstance(t, (int, float)) and isinstance(g, (int, float))]
            if not seg:
                continue
            t, g = seg[-1]
            if t - g > 0:
                q_obs[x["driver_number"]].append((i, g / (t - g) * 100))
    q_team = defaultdict(list)
    for n, obs in q_obs.items():
        for i, v in obs:
            q_team[team_in_race[i].get(n)].append((i, v))
    q_team_mu = {t: robust_mean(v, w_pace, clip=1.0)[0] for t, v in q_team.items() if t}
    q_res_s, q_res_d = [], []
    q_resid = defaultdict(dict)
    for n, d in drivers.items():
        obs = q_obs.get(n, [])
        tq = q_team_mu.get(d["team"], 1.5)
        if obs:
            mu, wsum, x, idx = robust_mean(obs, w_pace, clip=1.0, tail="quali")
            d["quali"] = (mu * wsum + tq * 1.5) / (wsum + 1.5)
            for i, xv in zip(idx, x):
                q_resid[i][n] = xv - mu
        else:
            d["quali"] = tq
    for i, rr in q_resid.items():
        by_team = defaultdict(list)
        for n, v in rr.items():
            by_team[team_in_race[i].get(n)].append(v)
        for t, v in by_team.items():
            if len(v) == 2:
                q_res_s.append((v[0] + v[1]) / 2); q_res_d.append((v[0] - v[1]) / 2)
    pairs = []
    for i, rr in q_resid.items():
        by_team = defaultdict(list)
        for n, v in rr.items():
            by_team[team_in_race[i].get(n)].append(v)
        for t, v in by_team.items():
            if (i, t) in race_team_resid:
                pairs.append((race_team_resid[(i, t)], float(np.mean(v))))
    form_quali_corr = float(np.clip(np.corrcoef(np.array(pairs).T)[0, 1], 0.0, 0.95)) if len(pairs) > 20 else 0.5
    quali_form = dict(team_sd=float(np.sqrt(max(np.var(q_res_s) - np.var(q_res_d), 0.0))),
                      driver_sd=float(np.sqrt(2 * np.var(q_res_d))))

    # ---- starts: grid -> end of lap 1 ---------------------------------------------------------
    start_delta = defaultdict(list)
    lap1_gaps = defaultdict(list)
    all_delta = []
    for i, r in enumerate(races):
        if i not in grids:
            continue
        laps = r["laps"]
        l2 = laps[laps["lap_number"] == 2].dropna(subset=["t0"]).sort_values("t0")
        if len(l2) < 10:
            continue
        if any(e["kind"] in ("SC", "RED") and (e.get("lap0") or 99) <= 1 for e in r["neut"]):
            continue
        order = list(l2["driver_number"])
        lead_t = l2["t0"].iloc[0]
        for pos, (n, t) in enumerate(zip(order, l2["t0"]), 1):
            g = grids[i].get(n)
            if g:
                start_delta[n].append(pos - g)
                all_delta.append(pos - g)
            if r["wet"] < 0.10:
                lap1_gaps[pos].append(t - lead_t)
    for n, d in drivers.items():
        v = start_delta.get(n, [])
        d["start"] = float(np.sum(v) / (len(v) + 8.0))   # places gained(-)/lost(+) on lap 1, heavily shrunk
    gaps = []
    for p in range(1, 23):
        v = lap1_gaps.get(p, [])
        gaps.append(float(np.median(v)) if v else (gaps[-1] + 0.7 if gaps else 0.0))
    gaps = np.maximum.accumulate(gaps).tolist()
    # robust spread of lap-1 position changes (pit-lane starts and first-lap incidents are fat tails)
    q25, q75 = np.percentile(all_delta, [25, 75])
    start = dict(delta_sd=float(np.std(np.clip(all_delta, -6, 6))), delta_sd_raw=float(np.std(all_delta)),
                 delta_iqr_sd=float((q75 - q25) / 1.349), lap1_gap_by_pos=gaps)
    # how much races reshuffle the grid (used to calibrate the overtaking difficulty in the simulator)
    moves = []
    for i, r in enumerate(races):
        if i not in grids or r["wet"] >= 0.10:
            continue
        ch = [abs(x["position"] - grids[i][x["driver_number"]]) for x in r["result"]
              if x.get("position") and not x.get("dnf") and not x.get("dns") and not x.get("dsq") and x["driver_number"] in grids[i]]
        if len(ch) >= 12:
            moves.append(float(np.mean(ch)))
    start["grid_to_finish_abs_change"] = float(np.mean(moves)) if moves else None
    start["grid_to_finish_races"] = len(moves)
    # how strongly qualifying carries into the race (targets for the simulator's quali-race coupling)
    cp = dict(races=0, pole_led_lap1=0, lap1_leader_won=0, pole_won=0, front_row_won=0)
    for i, r in enumerate(races):
        if i not in grids:
            continue
        win = next((x["driver_number"] for x in r["result"] if x.get("position") == 1), None)
        pole = next((n for n, g in grids[i].items() if g == 1), None)
        l2 = r["laps"][r["laps"]["lap_number"] == 2].dropna(subset=["t0"]).sort_values("t0")
        if win is None or pole is None or l2.empty:
            continue
        lead1 = int(l2["driver_number"].iloc[0])
        cp["races"] += 1
        cp["pole_led_lap1"] += lead1 == pole
        cp["lap1_leader_won"] += lead1 == win
        cp["pole_won"] += pole == win
        cp["front_row_won"] += grids[i].get(win, 99) <= 2
    cp = {k: int(v) for k, v in cp.items()}
    # grid-to-finish movement of classified cars by grid position (mean absolute places, with standard error)
    buckets = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 14), (15, 22)]
    by = {bk: [] for bk in buckets}
    for i, r in enumerate(races):
        if i not in grids:
            continue
        for x in r["result"]:
            g = grids[i].get(x["driver_number"])
            if g and isinstance(x.get("position"), int) and not x.get("dnf") and not x.get("dns") and not x.get("dsq"):
                for lo, hi in buckets:
                    if lo <= g <= hi:
                        by[(lo, hi)].append(abs(x["position"] - g))
    cp["move"] = [dict(lo=lo, hi=hi, mean_abs=float(np.mean(v)), se=float(np.std(v) / np.sqrt(len(v))), n=len(v)) for (lo, hi), v in by.items()]

    # ---- reliability ---------------------------------------------------------------------------
    dnf_w = defaultdict(float); n_w = defaultdict(float); tdnf = defaultdict(float); tn = defaultdict(float)
    dnf_frac = []   # fraction of race distance completed at retirement
    tot_dnf = tot_n = 0.0
    dnf_events = []  # (race idx, driver, lap)
    for i, r in enumerate(races):
        total = max((x.get("number_of_laps") or 0) for x in r["result"]) or 1
        for x in r["result"]:
            n = x["driver_number"]
            if x.get("dns"):
                continue
            out = bool(x.get("dnf")) or bool(x.get("dsq"))
            n_w[n] += w_rel[i]; tn[team_in_race[i].get(n)] += w_rel[i]; tot_n += w_rel[i]
            if out:
                dnf_w[n] += w_rel[i]; tdnf[team_in_race[i].get(n)] += w_rel[i]; tot_dnf += w_rel[i]
                if x.get("dnf"):
                    done = x.get("number_of_laps") or 0
                    dnf_frac.append(done / total)
                    dnf_events.append((i, n, done + 1))
    p_field = tot_dnf / tot_n
    for n, d in drivers.items():
        t = d["team"]
        p_team = (tdnf[t] + 4 * p_field) / (tn[t] + 4)
        d["dnf"] = float((dnf_w[n] + 6 * p_team) / (n_w[n] + 6))
    lap1_share = float(np.mean([f <= 1.5 / 58 for f in dnf_frac])) if dnf_frac else 0.15
    reliability = dict(field_dnf_rate=float(p_field), lap1_share=lap1_share,
                       dnf_frac=sorted(round(f, 3) for f in dnf_frac if f > 1.5 / 58))

    # ---- neutralisations (safety car, VSC, red flag) ----------------------------------------------
    n_sc = n_vsc = n_red = 0
    sc_len, vsc_len, races_sc, races_vsc, races_red = [], [], 0, 0, 0
    linked = dict(SC=0, VSC=0, RED=0); unlinked = dict(SC=0, VSC=0, RED=0)
    sc_ratio, vsc_ratio = [], []
    for i, r in enumerate(races):
        kinds = [e["kind"] for e in r["neut"]]
        races_sc += "SC" in kinds; races_vsc += "VSC" in kinds; races_red += "RED" in kinds
        dn_laps = [lap for (ri, _, lap) in dnf_events if ri == i]
        used = set()
        for e in r["neut"]:
            l0 = e.get("lap0") or 1
            l1 = e.get("lap1") or l0
            if e["kind"] == "SC":
                n_sc += 1; sc_len.append(max(1, l1 - l0 + 1))
            elif e["kind"] == "VSC":
                n_vsc += 1; vsc_len.append(max(1, l1 - l0 + 1))
            else:
                n_red += 1
            hit = [k for k, lap in enumerate(dn_laps) if k not in used and -2 <= l0 - lap <= 1]
            if hit:
                used.add(hit[0]); linked[e["kind"]] += 1
            else:
                unlinked[e["kind"]] += 1
        if r["fit"]:
            laps = r["laps"]
            green = data.clean_laps(laps).groupby("driver_number")["lap_duration"].median()
            for kind, store in (("SC", sc_ratio), ("VSC", vsc_ratio)):
                d = laps[(laps["status"] == kind) & laps["lap_duration"].notna() & ~laps["pit_in"] & ~laps["pit_out"] & (laps["lap_number"] > 1)]
                rr = (d["lap_duration"] / d["driver_number"].map(green)).dropna()
                store.extend(rr.tolist())
    total_dnf = len(dnf_events)
    # Yas Marina history from OpenF1 (2023 onwards)
    yas_hist = []
    for year in (2023, 2024, 2025):
        for s in _sessions(year):
            if s["circuit_key"] == YAS and s["session_name"] == "Race":
                ne = data.neutralisations(s["session_key"])
                yas_hist.append(dict(year=year, SC=sum(e["kind"] == "SC" for e in ne), VSC=sum(e["kind"] == "VSC" for e in ne),
                                     RED=sum(e["kind"] == "RED" for e in ne)))
    n0 = 3.0  # prior weight (races) given to the 2026 season-wide rate
    def yas_scale(kind, season_rate):
        k = sum(h[kind] for h in yas_hist)
        post = (season_rate * n0 + k) / (n0 + len(yas_hist))
        return post / season_rate if season_rate > 0 else 1.0, post
    rate = dict(SC=n_sc / R, VSC=n_vsc / R, RED=n_red / R)
    scale = {k: yas_scale(k, rate[k]) for k in rate}
    neut = dict(
        season=dict(races=R, sc_periods=n_sc, vsc_periods=n_vsc, red_flags=n_red, races_with_sc=int(races_sc),
                    races_with_vsc=int(races_vsc), races_with_red=int(races_red), dnfs=total_dnf,
                    linked_to_dnf=linked, not_linked=unlinked),
        yas_history=yas_hist,
        yas_rate={k: scale[k][1] for k in rate}, yas_scale={k: scale[k][0] for k in rate},
        p_given_dnf={k: (linked[k] / total_dnf if total_dnf else 0.0) * scale[k][0] for k in rate},
        independent_rate={k: unlinked[k] / R * scale[k][0] for k in rate},
        sc_laps=sorted(sc_len), vsc_laps=sorted(vsc_len),
        sc_lap_ratio=float(np.percentile(sc_ratio, 75)) if sc_ratio else 1.5,
        vsc_lap_ratio=float(np.percentile(vsc_ratio, 75)) if vsc_ratio else 1.35,
    )

    # ---- pit stops ----------------------------------------------------------------------------------
    # stationary times; first-lap damage stops and >15 s repairs are left out (those cars are rarely still racing)
    stop_by_team = defaultdict(list)
    for i, r in enumerate(races):
        for p in o.get("pit", f"session_key={r['session']['session_key']}"):
            sd = p.get("stop_duration")
            if sd and 1.5 < sd <= 15 and (p.get("lap_number") or 0) > 2:
                stop_by_team[team_in_race[i].get(p["driver_number"])].append(sd)
    all_stops = np.array([s for v in stop_by_team.values() for s in v])
    field_slow = float(np.mean(all_stops > 5.0))
    pit_teams = {}
    for t, v in stop_by_team.items():
        v = np.array(v)
        pit_teams[t] = dict(median=float(np.median(v[v <= 5.0])), slow_rate=float(((v > 5.0).sum() + 10 * field_slow) / (len(v) + 10)), n=int(len(v)))
    slow = all_stops[all_stops > 5.0]
    pit_model = dict(teams=pit_teams, field_median=float(np.median(all_stops)),
                     normal_sd=float(np.std(all_stops[all_stops <= 5.0])),
                     slow_extra=sorted(np.round(slow - np.median(all_stops), 1).tolist()))

    # ---- Yas Marina: 2025 race as the circuit baseline, scaled to 2026 cars ---------------------------
    yas25 = next(s for s in _sessions(2025) if s["circuit_key"] == YAS and s["session_name"] == "Race")
    y_laps = data.race_laps(yas25["session_key"])
    y_fit = data.fit_race(y_laps)
    y_ref_fit = float(np.median(list(y_fit["driver"].values())))
    y_ref_raw = float(data.clean_laps(y_laps).groupby("driver_number")["lap_duration"].median().median())
    # pit-lane time loss: (in-lap + out-lap) minus two representative green laps of the same driver
    losses = []
    for n, g in y_laps.groupby("driver_number"):
        g = g.set_index("lap_number")
        for lap in g.index[g["pit_in"]]:
            if lap + 1 in g.index and lap - 1 in g.index and lap + 2 in g.index:
                a, b = g.loc[lap, "lap_duration"], g.loc[lap + 1, "lap_duration"]
                ref_in, ref_out = g.loc[lap - 1, "lap_duration"], g.loc[lap + 2, "lap_duration"]
                if all(isinstance(v, float) and v == v for v in (a, b, ref_in, ref_out)):
                    losses.append((a - ref_in, b - ref_out))
    in_loss = float(np.median([l[0] for l in losses])); out_loss = float(np.median([l[1] for l in losses]))
    y_stops = [p["stop_duration"] for p in o.get("pit", f"session_key={yas25['session_key']}") if p.get("stop_duration") and p["stop_duration"] < 6]
    y_stop_med = float(np.median(y_stops)) if y_stops else 2.5
    # leader's standing-start lap relative to the fitted lap-2 pace
    # leader's standing-start lap relative to the same driver's laps 2-4 (2025 Yas race)
    l2 = y_laps[y_laps["lap_number"] == 2].sort_values("t0").iloc[0]
    lead = y_laps[y_laps["driver_number"] == l2["driver_number"]].set_index("lap_number")
    lap1_extra = float(np.clip((lead.loc[2, "t0"] - lead.loc[1, "t0"]) - np.nanmedian([lead.loc[k, "lap_duration"] for k in (2, 3, 4)]), 2.0, 9.0))

    # 2025 -> 2026 lap-time scaling from circuits raced dry in both seasons
    races25 = completed_races(2025)
    by_circuit25 = {r["session"]["circuit_key"]: r for r in races25}
    ratios, deg_pairs, off_pairs, fuel_pairs = [], defaultdict(list), [], []
    for i, r in enumerate(races):
        r25 = by_circuit25.get(r["session"]["circuit_key"])
        if not r25 or not r["fit"] or not r25["fit"] or not r["ref_raw"] or not r25["ref_raw"]:
            continue
        ratios.append(dict(i=i, circuit=r["session"]["circuit_short_name"], ratio=r["ref_raw"] / r25["ref_raw"]))
        ref25 = float(np.median(list(r25["fit"]["driver"].values())))
        for c in ("MEDIUM", "HARD", "SOFT"):
            if c in r["fit"]["deg"] and c in r25["fit"]["deg"]:
                deg_pairs[c].append((r["fit"]["deg"][c] / r["ref_fit"] * 100, r25["fit"]["deg"][c] / ref25 * 100))
        if "HARD" in r["fit"]["offset"] and "HARD" in r25["fit"]["offset"] and r["fit"]["base"] == r25["fit"]["base"] == "MEDIUM":
            off_pairs.append((r["fit"]["offset"]["HARD"] / r["ref_fit"] * 100, r25["fit"]["offset"]["HARD"] / ref25 * 100))
        fuel_pairs.append((r["fit"]["fuel"] * r["fit"]["total_laps"] / r["ref_fit"] * 100,
                           r25["fit"]["fuel"] * r25["fit"]["total_laps"] / ref25 * 100))
    # overtaking: on-track swaps per green lap at Yas in 2025, scaled by how 2026 cars race at shared circuits
    yas_pass, yas_pass_laps = data.pass_rate(y_laps)
    pr = []
    for i, r in enumerate(races):
        r25 = by_circuit25.get(r["session"]["circuit_key"])
        if not r25 or r["wet"] >= 0.10 or r25["wet"] >= 0.10:
            continue
        a26, n26 = data.pass_rate(r["laps"]); a25, n25 = data.pass_rate(r25["laps"])
        if a26 and a25 and n26 >= 15 and n25 >= 15:
            pr.append(dict(circuit=r["session"]["circuit_short_name"], r26=a26, r25=a25))
    pass_ratio = float(np.median([x["r26"] / x["r25"] for x in pr])) if pr else 1.0
    overtake = dict(yas25_rate=yas_pass, yas25_green_laps=yas_pass_laps, season_ratio=pass_ratio,
                    target_rate=yas_pass * pass_ratio, circuits=pr)
    recent = ratios[-8:]
    car_ratio = float(np.median([x["ratio"] for x in recent]))
    car_ratio_iqr = [float(np.percentile([x["ratio"] for x in recent], q)) for q in (25, 75)]
    ref26 = y_ref_fit * car_ratio

    def season_shift(pairs):
        a = np.array(pairs)
        return float(np.median(a[:, 0])), float(np.median(a[:, 1]))
    tyre = {}
    y_pct = lambda v: v / y_ref_fit * 100
    for c in ("MEDIUM", "HARD"):
        m26, m25 = season_shift(deg_pairs[c])
        factor = float(np.clip(m26 / m25 if m25 > 0 else 1.0, 0.5, 2.0))
        tyre[c] = dict(deg_pct=y_pct(y_fit["deg"][c]) * factor, yas25_deg_pct=y_pct(y_fit["deg"][c]),
                       season26_deg_pct=m26, season25_deg_pct=m25, factor=factor)
    o26, o25 = season_shift(off_pairs)
    tyre["MEDIUM"]["offset_pct"] = 0.0
    tyre["HARD"]["offset_pct"] = y_pct(y_fit["offset"]["HARD"]) + (o26 - o25)
    tyre["HARD"]["yas25_offset_pct"] = y_pct(y_fit["offset"]["HARD"])
    tyre["MEDIUM"]["yas25_offset_pct"] = 0.0
    # SOFT is not modelled: at Yas in 2025 only three cars raced it, for 8 laps or fewer, too little to fit.
    soft_laps_yas25 = int((y_laps["compound"] == "SOFT").sum())
    f26, f25 = season_shift(fuel_pairs)
    fuel_total_pct = y_pct(y_fit["fuel"] * 58) * float(np.clip(f26 / f25 if f25 else 1.0, 0.6, 1.6))

    trk = track.load()
    circuit = dict(
        name="Yas Marina Circuit", laps=58, length_km=trk["length_m"] / 1000,
        ref_lap_2025=y_ref_fit, ref_lap_raw_2025=y_ref_raw, car_ratio=car_ratio, car_ratio_iqr=car_ratio_iqr,
        car_ratio_circuits=ratios, ref_lap=ref26, fuel_total_pct=fuel_total_pct, tyre=tyre,
        pit_in_loss=in_loss, pit_out_loss=out_loss, pit_stop_median_2025=y_stop_med,
        soft_laps_2025=soft_laps_yas25, lap1_extra=lap1_extra, lap_sigma_2025_pct=y_fit["sigma"] / y_ref_fit * 100,
        strategies_2025=_strategies(yas25["session_key"]),
    )

    # ---- championship ----------------------------------------------------------------------------------
    pts = defaultdict(float); wins = defaultdict(int)
    for s in s26:
        if s["session_name"] in ("Race", "Sprint") and s["date_start"] < NOW:
            for x in o.get("session_result", f"session_key={s['session_key']}"):
                pts[x["driver_number"]] += x.get("points") or 0
                if s["session_name"] == "Race" and x.get("position") == 1:
                    wins[x["driver_number"]] += 1
    names = {}
    for tr in team_in_race:
        pass
    for r in races:
        for d in o.get("drivers", f"session_key={r['session']['session_key']}"):
            names[d["driver_number"]] = (d["name_acronym"], d["full_name"], d["team_name"])
    standings = sorted(({"number": n, "code": names.get(n, ("?",))[0], "name": names.get(n, ("?", "?"))[1],
                         "team": names.get(n, ("?", "?", "?"))[2], "points": p, "wins": wins.get(n, 0)} for n, p in pts.items()),
                       key=lambda x: -x["points"])

    model = dict(
        generated=NOW, season_races=[dict(key=r["session"]["session_key"], circuit=r["session"]["circuit_short_name"],
                                          date=r["session"]["date_start"][:10], wet_share=round(r["wet"], 3), fitted=bool(r["fit"]),
                                          weight=round(w_pace[i], 3)) for i, r in enumerate(races)],
        drivers=sorted(drivers.values(), key=lambda d: d["pace"]), form=form, quali_form=quali_form, start=start,
        form_quali_corr=form_quali_corr, pit_lane_time=trk["pit"]["lane_time_2025_s"] - 2.3 + y_stop_med,
        overtake=overtake, coupling_targets=cp,
        tails={k: dict(p=len(v["excess"]) / v["n"], excess=sorted(round(e, 3) for e in v["excess"]), n=v["n"]) for k, v in tails.items()}, reliability=reliability, neutralisation=neut, pit=pit_model, circuit=circuit, standings=standings,
        team_pace=team_pace,
    )
    with open(OUT, "w") as f:
        json.dump(model, f, indent=1)
    return model


def _strategies(session_key):
    st = sorted(o.get("stints", f"session_key={session_key}"), key=lambda x: (x["driver_number"], x["stint_number"]))
    by = defaultdict(list)
    for x in st:
        if x["lap_start"] and x["lap_end"]:
            by[x["driver_number"]].append([x["compound"], x["lap_start"], x["lap_end"]])
    return {str(k): v for k, v in by.items()}


if __name__ == "__main__":
    m = build()
    c = m["circuit"]
    print(f"\nYas ref lap 2025 {c['ref_lap_2025']:.3f}s x {c['car_ratio']:.4f} -> 2026 {c['ref_lap']:.3f}s  (IQR {c['car_ratio_iqr']})")
    print("tyres", json.dumps(c["tyre"], indent=0)[:900])
    print("fuel total %", c["fuel_total_pct"], "pit loss in/out", c["pit_in_loss"], c["pit_out_loss"], "lap1 extra", c["lap1_extra"])
    print("form", m["form"], "quali form", m["quali_form"], "start sd", m["start"]["delta_sd"])
    print("neutralisation", json.dumps({k: v for k, v in m["neutralisation"].items() if k not in ("sc_laps", "vsc_laps")}))
    print("sc laps", m["neutralisation"]["sc_laps"], "vsc laps", m["neutralisation"]["vsc_laps"])
    print("reliability", m["reliability"]["field_dnf_rate"], m["reliability"]["lap1_share"])
    print("overtake", {k: v for k, v in m["overtake"].items() if k != "circuits"}, [(x["circuit"], round(x["r26"], 2), round(x["r25"], 2)) for x in m["overtake"]["circuits"]])
    print("pit", m["pit"]["field_median"], m["pit"]["normal_sd"], {t: (round(v["median"], 2), round(v["slow_rate"], 2)) for t, v in m["pit"]["teams"].items()})
    print(f"{'drv':<5}{'team':<18}{'race%':>7}{'quali%':>8}{'start':>7}{'dnf':>6}{'sig%':>6}  n")
    for d in m["drivers"]:
        print(f"{d['code']:<5}{d['team']:<18}{d['pace']:>7.2f}{d['quali']:>8.2f}{d['start']:>7.2f}{d['dnf']:>6.2f}{d['lap_sigma']:>6.2f}  {d['pace_races']}")
    print("standings", [(s["code"], s["points"]) for s in m["standings"][:6]])
