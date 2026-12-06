"""Monte Carlo over the race, pick representative races, and export everything the viewer needs."""
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

from . import track
from .sim import Params, Race

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "data", "model.json")
OUT = os.path.join(ROOT, "data", "simulation.json")
SEED = 20261206
QSEG = [None]   # qualifying segment parameters (quali.measure), set in main()
LAST_QCUT = [None]
GRID_SOURCE = [None]
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]


def monte_carlo(P, n_sims, seed=SEED, log=print):
    n = P.n
    pos = np.zeros((n_sims, n), np.int16)
    grid = np.zeros((n_sims, n), np.int16)
    meta = np.zeros((n_sims, 7))  # n_sc, n_vsc, n_red, n_dnf, t_win, mean stops, classified (90% of race distance)
    qcut = np.full((n_sims, 3), np.nan)   # % gaps in a simulated qualifying: Q1 cut-off, Q2 cut-off, P2 to pole
    need = int(0.9 * P.laps)
    t0 = time.time()
    for k in range(n_sims):
        r = Race(P, np.random.default_rng([seed, k])).run()
        for p, i in enumerate(r["order"]):
            pos[k, i] = p + 1
        for p, i in enumerate(r["grid"]):
            grid[k, i] = p + 1
        if r.get("q_cut"):
            qcut[k] = r["q_cut"]
        meta[k] = (r["n_sc"], r["n_vsc"], r["n_red"], len(r["dnf"]), r["t_win"], np.mean(r["stops"]),
                   sum(1 for x in r["laps_done"] if x >= need))
        pos[k, r["dnf"]] *= -1   # negative = not classified (retired)
    log(f"{n_sims} races simulated in {time.time() - t0:.1f}s")
    LAST_QCUT[0] = qcut
    return pos, grid, meta


def sim_pass_rate(r, P):
    """Same definition as data.pass_rate, applied to one simulated race."""
    N, n = P.laps, P.n
    inlap = [{p["lap"] for p in r["pits"][i]} for i in range(n)]
    swaps = laps = 0
    for lap in range(3, N + 1):
        if r["status"][lap - 1] != "GREEN" or r["status"][lap - 2] != "GREEN":
            continue
        ok = [i for i in range(n) if len(r["hist_T"][i]) >= lap and lap not in inlap[i] and lap - 1 not in inlap[i] and lap - 2 not in inlap[i]]
        if len(ok) < 6:
            continue
        ok.sort(key=lambda i: r["hist_T"][i][lap - 2])
        tb = [r["hist_T"][i][lap - 1] for i in ok]
        swaps += sum(1 for x in range(len(tb)) for y in range(x + 1, len(tb)) if tb[x] > tb[y])
        laps += 1
    return swaps, laps


def calibrate_tau(model, log=print, **kw):
    """Pick the overtaking difficulty so simulated on-track swaps per green lap match the data-derived target."""
    target = model["overtake"]["target_rate"]
    best, rows = None, []
    for tau in (0.3, 0.5, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0):
        P = Params(model, overtake_tau=tau, **kw)
        sw = lp = 0
        for k in range(150):
            r = Race(P, np.random.default_rng([99, k]), record=True).run()
            a, b = sim_pass_rate(r, P)
            sw += a; lp += b
        rate = sw / lp
        rows.append((tau, rate))
        log(f"  tau={tau:<4} swaps per green lap = {rate:.3f}  (target {target:.3f})")
    # interpolate in log(tau)
    rows.sort()
    for (t0, r0), (t1, r1) in zip(rows, rows[1:]):
        if (r0 - target) * (r1 - target) <= 0 and r0 != r1:
            f = (r0 - target) / (r0 - r1)
            return float(math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0)))), target
    return (rows[0][0] if abs(rows[0][1] - target) < abs(rows[-1][1] - target) else rows[-1][0]), target


def coupling_stats(P, n, seed=31):
    """How qualifying carries into the race in the simulator, measured the same way as the 2026 data."""
    pw = fr = ll = lw = 0
    mv = {}
    for k in range(n):
        r = Race(P, np.random.default_rng([seed, k])).run()
        w, g = r["order"][0], r["grid"]
        pw += w == g[0]; fr += w in g[:2]; ll += r["lap1_leader"] == g[0]; lw += r["lap1_leader"] == w
        gp = {d: i + 1 for i, d in enumerate(g)}
        for p_, d in enumerate(r["order"], 1):
            if d not in r["dnf"]:
                mv.setdefault(gp[d], []).append(abs(p_ - gp[d]))
    return dict(pole_won=pw / n, front_row_won=fr / n, pole_led_lap1=ll / n, lap1_leader_won=lw / n, move=mv)


def calibrate_coupling(model, tau, log=print):
    """Fit three numbers to 2026 races: how much of qualifying form carries into the race (rho) and how often /
    how badly a car loses time in a one-off incident. Targets: how often the pole-sitter, a front-row starter and
    the lap-1 leader won, and how far classified cars finished from their grid slot, by grid position."""
    import copy
    ct = model["coupling_targets"]
    N = ct["races"]
    # the targets are season-wide, so calibrate with season-wide safety-car rates (not the calmer Yas Marina ones)
    season = copy.deepcopy(model)
    nz = season["neutralisation"]
    for k in ("SC", "VSC", "RED"):
        sc = nz["yas_scale"][k] or 1.0
        nz["p_given_dnf"][k] /= sc; nz["independent_rate"][k] /= sc
    best, table = None, []
    for rho in (0.85, 0.95, 1.0):
        for inc_p, inc_mean in ((0.0, 16.0), (0.15, 16.0), (0.3, 16.0)):
            P = Params(season, overtake_tau=tau, rho=rho, incidents=(inc_p, inc_mean))
            st = coupling_stats(P, 2500)
            nll = -sum(ct[k] * math.log(st[k]) + (N - ct[k]) * math.log(1 - st[k]) for k in ("pole_won", "front_row_won", "lap1_leader_won"))
            z2, sims = 0.0, []
            for b in ct["move"]:
                sim = float(np.mean(np.concatenate([st["move"].get(g, []) for g in range(b["lo"], b["hi"] + 1)])))
                sims.append(sim)
                if b["hi"] <= 8:      # points-paying end of the grid; the back is dominated by penalties and pit-lane starts
                    z2 += ((sim - b["mean_abs"]) / b["se"]) ** 2
            loss = nll + 0.5 * z2
            row = dict(rho=rho, inc_p=inc_p, inc_mean=inc_mean, pole_won=st["pole_won"], front_row_won=st["front_row_won"],
                       lap1_leader_won=st["lap1_leader_won"], pole_led_lap1=st["pole_led_lap1"], move=sims, loss=loss)
            table.append(row)
            log(f"  rho={rho:<4} incidents p={inc_p:<4}: pole wins {st['pole_won']:.2f}, front row {st['front_row_won']:.2f}, "
                f"lap-1 leader {st['lap1_leader_won']:.2f}, pole leads lap 1 {st['pole_led_lap1']:.2f}, move {[round(x, 2) for x in sims]}, loss {loss:.2f}")
            if best is None or loss < best["loss"]:
                best = row
    return best


def pick(pos, grid, mask, mean_pos, mean_grid):
    """Index of the simulated race closest to the Monte Carlo consensus (finishing order and grid) within mask."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    a = np.abs(pos[idx]).astype(float)
    dist = np.abs(a - mean_pos[None, :]).sum(1) + np.abs(grid[idx] - mean_grid[None, :]).sum(1)
    return int(idx[np.argmin(dist)])


def fmt_gap(t):
    return f"+{t:.3f}s" if t < 60 else f"+{int(t // 60)}:{t % 60:06.3f}"


def export_race(P, k, seed=SEED):
    r = Race(P, np.random.default_rng([seed, k]), record=True).run()
    N, codes = P.laps, P.codes
    cars = []
    for i in range(P.n):
        h = r["hist_T"][i]
        stints, comps = [], r["hist_comp"][i]
        for lap0, c in enumerate(comps):
            if lap0 == 0 or c != comps[lap0 - 1] or r["hist_age"][i][lap0] == 0 and lap0 > 0:
                stints.append([c[0], lap0 + 1])
        if not stints:   # retired on lap 1: never completed a lap
            stints = [[r["start_comp"][i][0], 1]]
        dn = None
        if r["dnf_lap"][i]:
            L = r["dnf_lap"][i]
            dn = dict(lap=L, frac=round(r["dnf_frac"][i], 3), t=round((h[L - 2] if L >= 2 else 0.0) + r["dnf_frac"][i] * P.ref, 3))
        cars.append(dict(T=[round(t, 3) for t in h], stints=stints, pits=r["pits"][i], dnf=dn,
                         laps=r["laps_done"][i], start=r["start_comp"][i][0]))
    order = r["order"]
    win = order[0]
    t_win = r["t_win"]
    # running order at the end of each lap (for the lap chart and event log)
    lap_order = []
    for lap in range(1, N + 1):
        run = [(r["hist_T"][i][lap - 1], i) for i in range(P.n) if len(r["hist_T"][i]) >= lap]
        lap_order.append([i for _, i in sorted(run)])
    events = [dict(lap=1, t=0.0, kind="start", text="Lights out at Yas Marina")]
    l1 = lap_order[0]
    gained = sorted(((r["grid"].index(i) - l1.index(i), i) for i in l1), reverse=True)
    if gained and gained[0][0] >= 2:
        g, i = gained[0]
        events.append(dict(lap=1, t=r["hist_T"][l1[0]][0], kind="start", text=f"{codes[i]} gains {g} places on lap 1, up to P{l1.index(i) + 1}"))
    for i in range(P.n):
        for p in r["pits"][i]:
            t = r["hist_T"][i][p["lap"] - 1]
            note = "" if p["under"] == "GREEN" else f" under {p['under']}"
            slow = " (slow stop)" if p["stop"] > 5 else ""
            events.append(dict(lap=p["lap"], t=t, kind="pit", text=f"{codes[i]} pits{note}: {p['comp'].title()} tires, {p['stop']:.1f}s{slow}"))
        if r["dnf_lap"][i]:
            L = r["dnf_lap"][i]
            t = cars[i]["dnf"]["t"]
            events.append(dict(lap=L, t=t, kind="dnf", text=f"{codes[i]} retires"))
    lead_T = lambda lap: min(r["hist_T"][i][lap - 1] for i in range(P.n) if len(r["hist_T"][i]) >= lap)
    periods = []
    for p in r["periods"]:
        c = p["cause"]
        t_inc = cars[c]["dnf"]["t"] if c is not None and cars[c]["dnf"] else lead_T(p["lap0"]) - 0.3 * P.ref
        if p["kind"] == "RED":
            t_end = lead_T(p["lap0"]); t_inc = min(t_inc, t_end - 20); t_dep = t_inc
        else:
            t_dep = max(t_inc, lead_T(p["lap0"])); t_end = max(lead_T(p["lap1"]), t_dep + 30)
        q = dict(p, t_inc=round(t_inc, 2), t_deploy=round(t_dep, 2), t_end=round(t_end, 2))
        periods.append(q)
        cause = f" ({codes[c]} stopped on track)" if c is not None else (" (track blocked)" if p["kind"] == "RED" else " (debris on track)")
        if p["kind"] == "SC":
            events.append(dict(lap=p["lap0"], t=t_dep, kind="sc", text=f"Safety car deployed{cause}"))
            events.append(dict(lap=p["lap1"], t=t_end - 25, kind="sc", text="Safety car in this lap"))
            if p["lap1"] < N:
                events.append(dict(lap=p["lap1"] + 1, t=t_end, kind="green", text="Green flag, racing resumes"))
        elif p["kind"] == "VSC":
            events.append(dict(lap=p["lap0"], t=t_dep, kind="vsc", text=f"Virtual safety car deployed{cause}"))
            events.append(dict(lap=p["lap1"], t=t_end, kind="green", text="VSC ending, green flag"))
        else:
            events.append(dict(lap=p["lap0"], t=t_inc, kind="red", text=f"Red flag{cause}. Race suspended"))
            events.append(dict(lap=p["lap0"] + 1, t=t_end, kind="green", text="Standing restart"))
    for i, lap, loss in r["incidents"]:
        if loss >= 4:
            events.append(dict(lap=lap, t=r["hist_T"][i][lap - 1] - loss, kind="dnf", text=f"{codes[i]} loses {loss:.0f}s (off track)"))
    # lead changes and on-track passes inside the top ten
    for lap, a, b in r["passes"]:
        pa = lap_order[lap - 1].index(a) + 1 if a in lap_order[lap - 1] else 99
        if pa <= 10 and b in lap_order[lap - 1] and lap_order[lap - 1].index(b) + 1 == pa + 1:
            t = r["hist_T"][a][lap - 1] - P.ref * 0.35
            events.append(dict(lap=lap, t=t, kind="pass", text=f"{codes[a]} passes {codes[b]} for P{pa}"))
    events.append(dict(lap=N, t=t_win, kind="flag", text=f"Chequered flag: {codes[win]} wins the Abu Dhabi Grand Prix"))
    events.sort(key=lambda e: e["t"])
    # classification
    result = []
    for p, i in enumerate(order):
        c = cars[i]
        if c["dnf"]:
            gap = "DNF"
        elif i == win:
            h, rem = divmod(t_win, 3600); m, s = divmod(rem, 60)
            gap = f"{int(h)}:{int(m):02d}:{s:06.3f}"
        elif c["laps"] < N:
            gap = f"+{N - c['laps']} lap" + ("s" if N - c["laps"] > 1 else "")
        else:
            gap = fmt_gap(r["t_fin"][i] - t_win)
        result.append(dict(pos=p + 1, i=i, gap=gap, grid=r["grid"].index(i) + 1, stops=len(c["pits"]),
                           pts=POINTS[p] if p < 10 and not c["dnf"] else 0))
    # fastest lap
    best = (1e9, None, None)
    for i in range(P.n):
        h = r["hist_T"][i]
        for lap in range(2, len(h)):
            lt = h[lap] - h[lap - 1]
            if lt < best[0]:
                best = (lt, i, lap + 1)
    return dict(sim=k, grid=r["grid"], order=order, status=r["status"], periods=periods, cars=cars, events=events,
                result=result, t_win=round(t_win, 3), fastest=dict(time=round(best[0], 3), i=best[1], lap=best[2]),
                counts=dict(sc=r["n_sc"], vsc=r["n_vsc"], red=r["n_red"], dnf=len(r["dnf"])))


def real_grid(model):
    """Grid from the Abu Dhabi qualifying session, once OpenF1 has it. Returns driver indices in grid order, or None."""
    from . import openf1 as o
    try:
        ss = o.get("sessions", "year=2026", refresh=True)
        q = next(x for x in ss if x["circuit_key"] == 70 and x["session_name"] == "Qualifying")
        g = o.get("starting_grid", f"session_key={q['session_key']}", refresh=True)
    except Exception:
        return None
    nums = [d["number"] for d in model["drivers"]]
    source = "starting grid"
    if not g:   # official starting grid not published yet: use the qualifying classification (no penalties applied)
        g = [x for x in o.get("session_result", f"session_key={q['session_key']}", refresh=True) if isinstance(x.get("position"), int)]
        source = "qualifying classification"
    order = [nums.index(x["driver_number"]) for x in sorted((x for x in g if x.get("position")), key=lambda x: x["position"]) if x["driver_number"] in nums]
    if len(order) < len(nums) - 2:
        return None
    GRID_SOURCE[0] = source
    # how far above or below their usual qualifying level each driver was (carried into race form)
    z = [0.0] * len(nums)
    tot = math.hypot(model["quali_form"]["team_sd"], model["quali_form"]["driver_sd"])
    for x in o.get("session_result", f"session_key={q['session_key']}", refresh=True):
        dur, gap = x.get("duration"), x.get("gap_to_leader")
        if x["driver_number"] in nums and isinstance(dur, list) and isinstance(gap, list):
            seg = [(t, gg) for t, gg in zip(dur, gap) if isinstance(t, (int, float)) and isinstance(gg, (int, float))]
            if seg and seg[-1][0] - seg[-1][1] > 0:
                i = nums.index(x["driver_number"])
                obs = seg[-1][1] / (seg[-1][0] - seg[-1][1]) * 100
                z[i] = float(np.clip((obs - model["drivers"][i]["quali"]) / tot, -2.5, 2.5))
    return order + [i for i in range(len(nums)) if i not in order], z


def _validation():
    """The walk-forward results behind the source weights, trimmed for the page."""
    from . import season
    if not os.path.exists(season.VALIDATION):
        return None
    with open(season.VALIDATION) as f:
        v = json.load(f)
    r, q = v["race"], v["quali"]
    return dict(weights=v["weights"], method=v["method"], retirements=v.get("retirements"),
                race=dict(grands_prix_only=r["grands_prix_only"], best=r["best"], p_better=r["p_better"], by_source=r["by_source"]),
                quali=dict(qualifying_only=q["qualifying_only"], best=q["best"], p_better=q["p_better"], by_weight=q["by_weight"]))


def main(n_sims=20000):
    with open(MODEL) as f:
        model = json.load(f)
    from . import practice
    model, practice_update = practice.apply(model)
    rg = real_grid(model)
    grid, quali_z = rg if rg else (None, None)
    print("grid:", f"real qualifying result ({GRID_SOURCE[0]})" if grid else "simulated from season qualifying pace (qualifying not run yet)")
    print("quali-race coupling and incidents:")
    from . import quali
    QSEG[0] = quali.measure()
    cpl = calibrate_coupling(model, 1.5)
    kw = dict(rho=cpl["rho"], incidents=(cpl["inc_p"], cpl["inc_mean"]))
    tau, target = calibrate_tau(model, **kw)
    print(f"overtaking tau = {tau:.2f}, coupling {kw}")
    P = Params(model, overtake_tau=tau, grid=grid, quali_z=quali_z, **kw)
    grid_source = "qualifying" if grid else "simulated"
    pos, grid, meta = monte_carlo(P, n_sims)
    # qualifying as a session: Q1/Q2/Q3 knockout with per-segment noise (quali.py), same driver inputs as the grid draw
    from .sim import simulate_qualifying
    qrng = np.random.default_rng(SEED + 7)
    qg = np.zeros((n_sims, P.n), np.int16); qc = np.zeros((n_sims, 3))
    for k in range(n_sims):
        gq, qc[k] = simulate_qualifying(P, qrng, QSEG[0])
        qg[k, gq] = np.arange(1, P.n + 1)
    LAST_QCUT[0] = qc
    n = P.n
    a = np.abs(pos)
    classified = pos > 0
    mean_pos = a.mean(0)
    win = (pos == 1).mean(0); podium = ((pos > 0) & (pos <= 3)).mean(0); points = ((pos > 0) & (pos <= 10)).mean(0)
    win_raw, win_cal = win.copy(), None
    cal_path = os.path.join(ROOT, "data", "race_calibration.json")
    if grid_source == "qualifying" and os.path.exists(cal_path):
        # the simulator under-converts pole positions (2026 replay: pole-sitter given 45%, won 61% of races);
        # scale the pole-sitter's odds by the factor fitted on that replay (race_check.py), then renormalise
        with open(cal_path) as f:
            win_cal = json.load(f)
        boost = np.ones(P.n); boost[P.fixed_grid[0]] = win_cal["pole_boost"]["odds_multiplier"]
        win = win_raw * boost / (win_raw * boost).sum()
    dist = np.stack([(a == p).mean(0) for p in range(1, n + 1)], 1)   # driver x position
    pole = (grid == 1).mean(0)
    exp_pts = np.zeros(n)
    for p, v in enumerate(POINTS, 1):
        exp_pts += (pos == p).mean(0) * v
    sc, vsc, red, ndnf = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3]
    # the reference lap is itself an estimate (2026/2025 ratio at this circuit): scale each race's time by a draw
    # of that error, so the winning-time range is honest. Season-wide spread before practice, regression
    # residual after it.
    ref_sd = model["circuit"].get("ref_lap_sd_pct", None)
    if ref_sd is None:
        rr = np.array([x["ratio"] for x in model["circuit"]["car_ratio_circuits"]])
        ref_sd = float(rr.std())
    else:
        ref_sd = ref_sd / 100
    t_all = meta[:, 4] * (1 + np.random.default_rng(SEED + 1).normal(0, ref_sd, n_sims))
    mc = dict(
        n_sims=n_sims, tau=tau, pass_target=target, coupling=cpl, coupling_targets=model["coupling_targets"],
        pole_wins=float(np.mean([(pos[k, g_] == 1) for k, g_ in enumerate(np.argmin(grid, axis=1))])), grid_move_sim=float(np.abs(a - grid)[classified].mean()),
        grid_move_2026=model["start"].get("grid_to_finish_abs_change"),
        win=win.round(4).tolist(), win_raw=win_raw.round(4).tolist(),
        win_calibration=None if win_cal is None else {k: v for k, v in win_cal.items() if k != "rows"}, podium=podium.round(4).tolist(), points=points.round(4).tolist(),
        mean_pos=mean_pos.round(2).tolist(), dnf=(~classified).mean(0).round(4).tolist(), pole=pole.round(4).tolist(),
        mean_grid=grid.mean(0).round(2).tolist(), exp_pts=exp_pts.round(2).tolist(), dist=dist.round(4).tolist(),
        quali=None if grid_source == "qualifying" else dict(
            format=QSEG[0]["format"], segment_sd=QSEG[0]["segment_sd"], evolution=[QSEG[0]["evolution_q2_q1"], QSEG[0]["evolution_q3_q2"]],
            sessions=QSEG[0]["sessions"],
            pole=(qg == 1).mean(0).round(4).tolist(), mean=qg.mean(0).round(2).tolist(),
            front=(qg <= 2).mean(0).round(4).tolist(), top3=(qg <= 3).mean(0).round(4).tolist(), q3=(qg <= 10).mean(0).round(4).tolist(),
            q2_out=((qg >= 11) & (qg <= n - 6)).mean(0).round(4).tolist(), q1_out=(qg > n - 6).mean(0).round(4).tolist(),
            median=np.median(qg, axis=0).tolist(), dist=np.stack([(qg == p).mean(0) for p in range(1, n + 1)], 1).round(4).tolist(),
            race_grid_pole=(grid == 1).mean(0).round(4).tolist(), cut_actual=QSEG[0]["cut_actual"],
            cut=[dict(p10=float(np.nanpercentile(LAST_QCUT[0][:, j], 10)), p50=float(np.nanpercentile(LAST_QCUT[0][:, j], 50)),
                      p90=float(np.nanpercentile(LAST_QCUT[0][:, j], 90))) for j in range(3)]),
        p_sc=float((sc > 0).mean()), p_vsc=float((vsc > 0).mean()), p_red=float((red > 0).mean()),
        p_any=float(((sc > 0) | (vsc > 0) | (red > 0)).mean()), p_green=float(((sc == 0) & (vsc == 0) & (red == 0)).mean()),
        mean_dnf=float(ndnf.mean()), dnf_hist={int(k): float(v) / n_sims for k, v in sorted(Counter(ndnf.astype(int)).items())},
        t_win=dict(median=float(np.median(t_all)), p10=float(np.percentile(t_all, 10)), p90=float(np.percentile(t_all, 90)),
                   green_median=float(np.median(t_all[(sc == 0) & (vsc == 0) & (red == 0)])),
                   ref_lap_sd_pct=ref_sd * 100, note="includes the uncertainty in the reference lap itself"),
        mean_stops=float(meta[:, 5].mean()),
        sc_dist={int(k): float(v) / n_sims for k, v in sorted(Counter(sc.astype(int)).items())}, sc_mean=float(sc.mean()),
        p_sc_or_red=float(((sc > 0) | (red > 0)).mean()),
        classified=dict(mean=float(meta[:, 6].mean()), median=float(np.median(meta[:, 6])), p10=float(np.percentile(meta[:, 6], 10)),
                        p90=float(np.percentile(meta[:, 6], 90)), need_laps=int(0.9 * P.laps),
                        dist={int(k): float(v) / n_sims for k, v in sorted(Counter(meta[:, 6].astype(int)).items())}),
    )
    # championship: points before the race + points scored in each simulated race
    st = {s["number"]: s["points"] for s in model["standings"]}
    wins_before = {s["number"]: s["wins"] for s in model["standings"]}
    nums = [d["number"] for d in P.drivers]
    before = np.array([st.get(x, 0.0) for x in nums])
    race_pts = np.zeros_like(pos, dtype=float)
    for p, v in enumerate(POINTS, 1):
        race_pts[pos == p] = v
    final = before[None, :] + race_pts
    # tie-break on wins (countback), then keep it simple
    w = np.array([wins_before.get(x, 0) for x in nums])[None, :] + (pos == 1)
    champ = np.argmax(final + w * 1e-3, axis=1)
    title = np.bincount(champ, minlength=n) / n_sims
    mc["title"] = title.round(4).tolist()
    mc["points_before"] = before.tolist()

    # ---- representative races ---------------------------------------------------------------------
    med_dnf = int(np.median(ndnf))
    typical_dnf = np.abs(ndnf - med_dnf) <= 1
    classes = {
        "green": (sc == 0) & (vsc == 0) & (red == 0),
        "vsc": (sc == 0) & (vsc > 0) & (red == 0),
        "sc": (sc > 0) & (red == 0),
        "red": red > 0,
    }
    share = {k: float(v.mean()) for k, v in classes.items()}
    labels = {"green": "Green-flag race", "vsc": "Virtual safety car race", "sc": "Safety car race", "red": "Red-flag race"}
    order_cls = sorted(share, key=lambda k: -share[k])
    scenarios = []
    for cls in order_cls:
        in_cls = classes[cls]
        winners = np.argmax(pos[in_cls] == 1, axis=1)
        counts = np.bincount(winners, minlength=n).astype(float)
        if win_cal is not None:
            counts *= boost                      # same pole calibration as the headline win odds
        modal = int(counts.argmax())
        mask = in_cls & (pos[:, modal] == 1) & typical_dnf
        mask &= {"green": True, "vsc": vsc == 1, "sc": (sc == 1) & (vsc == 0), "red": (red == 1) & (sc == 0) & (vsc <= 1)}[cls]
        k = pick(pos, grid, mask, mean_pos, grid.mean(0))
        if k is None:
            continue
        race = export_race(P, k)
        race.update(id=cls, label=labels[cls], share=share[cls], most_likely=(cls == order_cls[0]),
                    win_share=float(counts[modal] / counts.sum()))
        scenarios.append(race)
        print(f"scenario {cls:<6} share {share[cls]:.1%} sim #{k}: winner {P.codes[race['order'][0]]} ({race['win_share']:.0%} of this kind), counts {race['counts']}, time {race['t_win']:.1f}s")

    trk = track.load()
    out = dict(
        generated=model["generated"], seed=SEED, grid_source=grid_source, grid_detail=GRID_SOURCE[0] if grid_source == "qualifying" else None,
        practice=dict(sessions=practice_update["sessions"], ref_lap_before=model["circuit"]["ref_lap_before_fp1"], ref_lap=model["circuit"]["ref_lap"],
                      ratio_before=model["circuit"]["car_ratio_before_fp1"], circuit=practice_update["circuit"],
                      offsets={k: v["offsets"] for k, v in practice_update["today"].items()}, links=practice_update["links"],
                      shifts=practice_update["shifts"], short_run={k: v["short_run"] for k, v in practice_update["today"].items()},
                      long_run=practice_update.get("long_run")) if practice_update else None,
        sources=model.get("sources"), validation=_validation(),
        drivers=[dict(code=d["code"], name=d["name"], team=d["team"], colour=d["colour"], number=d["number"],
                      pace=round(d["pace"], 3), quali=round(d["quali"], 3), dnf=round(d["dnf"], 3)) for d in P.drivers],
        circuit=dict(name="Yas Marina Circuit", laps=P.laps, length_km=5.281, ref_lap=round(P.ref, 3),
                     ref_lap_2025=round(model["circuit"]["ref_lap_2025"], 3), car_ratio=model["circuit"]["car_ratio"],
                     pit_loss=round(P.pit_loss, 2), pit_loss_sc=round(P.pit_loss_sc, 2), pit_loss_vsc=round(P.pit_loss_vsc, 2),
                     pit_in=round(P.pit_in, 2), stop_ref=P.stop_ref, lane_time=model["pit_lane_time"],
                     tyre=model["circuit"]["tyre"], fuel_total_pct=model["circuit"]["fuel_total_pct"],
                     sc_ratio=P.sc_ratio, vsc_ratio=P.vsc_ratio),
        strategies=[dict(seq=[c[0] for c in s["seq"]], stops=list(s["stops"]), p=round(s["p"], 4), delta=round(s["delta"], 2))
                    for s in P.strategies if s["p"] >= 0.005],
        strategy_fit=P.strategy_fit,
        neutralisation=model["neutralisation"], overtake={k: v for k, v in model["overtake"].items() if k != "circuits"},
        form=model["form"], season_races=model["season_races"], standings=model["standings"][:8],
        track=trk, mc=mc, scenarios=scenarios,
    )
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o
    with open(OUT, "w") as f:
        json.dump(clean(out), f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
