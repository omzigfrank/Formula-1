"""How much should each extra 2026 source count? Walk-forward tests over the season.

Every Grand Prix from the fourth onward is predicted from the weekends before it, with sprints, practice long
runs and test days switched on at several weights relative to a Grand Prix (same recency half-life). The same
is done for qualifying with sprint qualifying. The weights with the lowest error are written to
data/validation.json, which model.py and weekend.py read. A source whose best weight is 0 adds nothing to
that estimate and the file says so.

    python -m f1sim.validate"""
import itertools
import json
from collections import defaultdict

import numpy as np

from . import model as M, openf1 as o, season

HALF_LIFE = M.HALF_LIFE_PACE
START = 3            # first Grand Prix predicted (index): three weekends of history before it
GRID = dict(sprint=(0.0, 0.25, 0.5, 0.75, 1.0), long_run=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5), testing=(0.0, 0.1, 0.25, 0.5))
GRID_SQ = (0.0, 0.25, 0.5, 0.75, 1.0)


def huber(e, c):
    a = np.abs(e)
    return np.where(a <= c, 0.5 * a ** 2, c * (a - 0.5 * c))


def race_events():
    """Every 2026 session that says something about race pace, as dict(src, when, gp, delta, teams)."""
    races = M.completed_races(2026)
    idx = {r["session"]["meeting_key"]: i for i, r in enumerate(races)}
    teams = lambda s: {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
    ev = []
    for i, r in enumerate(races):
        f, delta = r["fit"], {}
        if f:
            ref = float(np.median(list(f["driver"].values())))
            delta = {n: (v - ref) / ref * 100 for n, v in f["driver"].items()}
        ev.append(dict(src="race", when=float(i), gp=i, delta=delta, teams=teams(r["session"]), name=r["session"]["circuit_short_name"]))
    for sp in M.completed_races(2026, "Sprint"):
        gp = idx.get(sp["session"]["meeting_key"])
        if gp is not None:
            ev.append(dict(src="sprint", when=gp - 0.25, gp=gp, delta=season.sprint_delta(sp["laps"]) if sp["wet"] < 0.10 else {},
                           teams=teams(sp["session"]), name=sp["session"]["circuit_short_name"]))
    for lr in season.practice_long_runs():
        gp = idx.get(lr["session"]["meeting_key"])
        if lr["testing"]:
            ev.append(dict(src="testing", when=-1.5, gp=-1, delta=lr["fit"]["delta"], teams=lr["teams"], name=lr["session"]["session_name"]))
        elif gp is not None:
            ev.append(dict(src="long_run", when=gp - 0.5, gp=gp, delta=lr["fit"]["delta"], teams=lr["teams"], name=lr["session"]["circuit_short_name"]))
    return ev, len(races)


def quali_events():
    s26 = M._sessions(2026)
    races = M.completed_races(2026)
    ev = []
    for i, r in enumerate(races):
        for kind, src, when in (("Qualifying", "race", float(i)), ("Sprint Qualifying", "sprint", i - 0.5)):
            q = M.quali_for(r["session"]["meeting_key"], s26, kind)
            if q:
                g = season.quali_gaps(q["session_key"])
                if g:
                    ev.append(dict(src=src, when=when, gp=i, delta=g, name=r["session"]["circuit_short_name"],
                                   teams={d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={q['session_key']}")}))
    return ev, len(races)


def quali_alternatives():
    """Other 2026 data tried as evidence for qualifying pace, each against qualifying alone (same walk-forward):
    best laps of earlier weekends' practice sessions at several weights, and other ways of reading a
    qualifying result (mean of all segments, mean of the last two) instead of the last segment a driver ran."""
    from . import weekend as W
    s26 = M._sessions(2026)
    races = M.completed_races(2026)
    R = len(races)
    teams = lambda s: {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}

    def segments(sk, mode):
        out = {}
        for x in o.get("session_result", f"session_key={sk}"):
            dur, gap = x.get("duration"), x.get("gap_to_leader")
            if isinstance(dur, list) and isinstance(gap, list):
                seg = [g / (t - g) * 100 for t, g in zip(dur, gap) if isinstance(t, (int, float)) and isinstance(g, (int, float)) and t - g > 0]
                if seg:
                    out[x["driver_number"]] = {"last": seg[-1], "mean": float(np.mean(seg)), "last2": float(np.mean(seg[-2:]))}[mode]
        return out
    ev, measure = [], {}
    for i, r in enumerate(races):
        mk = r["session"]["meeting_key"]
        q = M.quali_for(mk, s26)
        if q:
            ev.append(dict(src="race", when=float(i), gp=i, delta=segments(q["session_key"], "last"), teams=teams(q), key=q["session_key"]))
        for kind, back in (("Practice 1", 0.8), ("Practice 2", 0.7), ("Practice 3", 0.6)):
            s = M.quali_for(mk, s26, kind)
            if s:
                g = {n: v for n, v in W._best_times(s)[1].items() if v is not None}
                if len(g) >= 15:
                    ev.append(dict(src=kind, when=i - back, gp=i, delta=g, teams=teams(s)))
    h = lambda k: score(walk_forward(ev, R, k, 1.0, default=1.5), 1.0)["huber"]
    out = dict(qualifying_only=h(dict(race=1.0)),
               practice_best_laps={kind: [dict(weight=w, huber=h({"race": 1.0, kind: w})) for w in (0.05, 0.1, 0.25, 0.5)]
                                   for kind in ("Practice 1", "Practice 2", "Practice 3")})
    for mode in ("mean", "last2"):
        errs = []
        for j in range(START, R):   # history read as `mode`, the session being predicted as the last segment
            sub = [dict(e, delta=segments(e["key"], mode)) if e["src"] == "race" and e["gp"] != j else e for e in ev if e["src"] == "race"]
            errs += walk_forward(sub, j + 1, dict(race=1.0), 1.0, start=j, default=1.5)
        measure[mode] = score(errs, 1.0)["huber"]
    out["segments"] = measure
    return out


def walk_forward(ev, R, k, clip, half_life=HALF_LIFE, start=START, default=0.0):
    """Predict each Grand Prix (or qualifying) j >= start from events of earlier weekends. k: source -> weight.
    Returns [(j, driver, actual - predicted)]."""
    out = []
    for j in range(start, R):
        tgt = next(e for e in ev if e["src"] == "race" and e["gp"] == j)
        if not tgt["delta"]:
            continue
        obs, tobs = defaultdict(list), defaultdict(list)
        # Grands Prix and sprints first; long runs are then levelled against what those say (season.align)
        for levelled in (False, True):
            prior_obs, prior_tobs = ({n: list(v) for n, v in obs.items()}, {t: list(v) for t, v in tobs.items()}) if levelled else (None, None)
            for e in ev:
                kk = k.get(e["src"], 0.0)
                if e["gp"] >= j or kk <= 0 or not e["delta"] or (e["src"] in ("long_run", "testing")) != levelled:
                    continue
                delta = season.align(e["delta"], season.estimate(prior_obs, prior_tobs, e["teams"], clip)) if levelled else e["delta"]
                w = 0.5 ** ((j - 1 - e["when"]) / half_life) * kk
                per = defaultdict(list)
                for n, v in delta.items():
                    obs[n].append((v, w)); per[e["teams"].get(n)].append(v)
                for t, v in per.items():
                    tobs[t].append((float(np.mean(v)), w))
        entry = {n: tgt["teams"].get(n) for n in tgt["delta"]}
        pred = season.estimate(obs, tobs, entry, clip, default=default)
        out += [(j, n, tgt["delta"][n] - pred[n]) for n in entry]
    return out


def dnf_walk_forward(k, start=START, half_life=M.HALF_LIFE_REL):
    """Retirement odds for each Grand Prix from the weekends before it (the model's own formula), with sprints
    counted at weight k by their share of a race distance. Returns the mean log loss and the number of starts."""
    races = M.completed_races(2026)
    idx = {r["session"]["meeting_key"]: i for i, r in enumerate(races)}
    teams = lambda s: {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
    laps = lambda r: max((x.get("number_of_laps") or 0) for x in r["result"]) or 1
    ev = [dict(gp=i, when=float(i), frac=1.0, k=1.0, res=r["result"], teams=teams(r["session"])) for i, r in enumerate(races)]
    for sp in M.completed_races(2026, "Sprint"):
        gp = idx.get(sp["session"]["meeting_key"])
        if gp is not None:
            ev.append(dict(gp=gp, when=gp - 0.25, frac=laps(sp) / laps(races[gp]), k=k, res=sp["result"], teams=teams(sp["session"]), sprint=True))
    ll, n_ = 0.0, 0
    for j in range(start, len(races)):
        nw, dw, tn, td = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
        tot_n = tot_d = 0.0
        for e in ev:
            if e["gp"] >= j or e["k"] <= 0:
                continue
            w = 0.5 ** ((j - 1 - e["when"]) / half_life) * e["k"]
            for x in e["res"]:
                if x.get("dns"):
                    continue
                n, t = x["driver_number"], e["teams"].get(x["driver_number"])
                nw[n] += w * e["frac"]; tn[t] += w * e["frac"]; tot_n += w * e["frac"]
                if x.get("dnf") or x.get("dsq"):
                    dw[n] += w; td[t] += w; tot_d += w
        pf = tot_d / tot_n
        tgt = ev[j]
        for x in tgt["res"]:
            if x.get("dns"):
                continue
            n, t = x["driver_number"], tgt["teams"].get(x["driver_number"])
            p = (dw[n] + 6 * (td[t] + 4 * pf) / (tn[t] + 4)) / (nw[n] + 6)
            p = min(max(p, 1e-4), 1 - 1e-4)
            y = bool(x.get("dnf") or x.get("dsq"))
            ll -= np.log(p) if y else np.log(1 - p); n_ += 1
    return float(ll / n_), n_


def score(errs, c):
    e = np.array([x[2] for x in errs])
    return dict(n=int(len(e)), huber=float(huber(e, c).mean()), rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()))


def paired(errs_a, errs_b, c, draws=4000, seed=7):
    """Share of bootstrap resamples of weekends in which b has the lower error than a."""
    by = defaultdict(lambda: [0.0, 0.0])
    for (j, _, ea), (_, _, eb) in zip(errs_a, errs_b):
        by[j][0] += float(huber(ea, c)); by[j][1] += float(huber(eb, c))
    d = np.array([a - b for a, b in by.values()])
    rng = np.random.default_rng(seed)
    return float((rng.choice(d, (draws, len(d))).sum(1) > 0).mean())


def build(log=print):
    ev, R = race_events()
    base_k = dict(race=1.0)
    ref = score(walk_forward(ev, R, base_k, 0.8, start=6), 0.8)
    log(f"Grands Prix only, from the 7th race (the earlier half-life check): RMSE {ref['rmse']:.4f} over {ref['n']} driver-races")
    base_errs = walk_forward(ev, R, base_k, 0.8)
    base = score(base_errs, 0.8)
    rows = []
    for ks, kl, kt in itertools.product(GRID["sprint"], GRID["long_run"], GRID["testing"]):
        k = dict(race=1.0, sprint=ks, long_run=kl, testing=kt)
        rows.append(dict(sprint=ks, long_run=kl, testing=kt, **score(walk_forward(ev, R, k, 0.8), 0.8)))
    best = min(rows, key=lambda r: r["huber"])
    kb = dict(race=1.0, sprint=best["sprint"], long_run=best["long_run"], testing=best["testing"])
    best_errs = walk_forward(ev, R, kb, 0.8)
    p_better = paired(base_errs, best_errs, 0.8)
    marg = {}
    for src in GRID:
        marg[src] = []
        for v in GRID[src]:
            k = dict(kb); k[src] = v
            marg[src].append(dict(weight=v, **score(walk_forward(ev, R, k, 0.8), 0.8)))
    alone = {src: [dict(weight=v, **score(walk_forward(ev, R, dict(race=1.0, **{src: v}), 0.8), 0.8)) for v in GRID[src]] for src in GRID}
    log(f"race pace, Grands Prix only: huber {base['huber']:.5f} rmse {base['rmse']:.4f} mae {base['mae']:.4f} (n {base['n']})")
    log(f"race pace, best weights {kb}: huber {best['huber']:.5f} rmse {best['rmse']:.4f} mae {best['mae']:.4f}; better in {p_better:.0%} of resamples")
    for src in GRID:
        log(f"  {src:<9}" + "  ".join(f"{r['weight']}: {r['huber']:.5f}" for r in marg[src]))

    qev, RQ = quali_events()
    qrows, qerrs = [], {}
    for v in GRID_SQ:
        qerrs[v] = walk_forward(qev, RQ, dict(race=1.0, sprint=v), 1.0, default=1.5)
        qrows.append(dict(weight=v, **score(qerrs[v], 1.0)))
    qbest = min(qrows, key=lambda r: r["huber"])
    q_better = paired(qerrs[0.0], qerrs[qbest["weight"]], 1.0) if qbest["weight"] > 0 else None
    log("qualifying, sprint qualifying weight: " + "  ".join(f"{r['weight']}: {r['huber']:.5f}" for r in qrows)
        + f" -> {qbest['weight']}" + (f" (better in {q_better:.0%} of resamples)" if q_better is not None else ""))

    drows = [dict(weight=v, log_loss=dnf_walk_forward(v)[0], n=dnf_walk_forward(v)[1]) for v in GRID_SQ]
    dbest = min(drows, key=lambda r: r["log_loss"])
    log("retirements, sprint weight: " + "  ".join(f"{r['weight']}: {r['log_loss']:.5f}" for r in drows) + f" -> {dbest['weight']} (n {dbest['n']})")

    qalt = quali_alternatives()
    best_fp = min((r["huber"] for v in qalt["practice_best_laps"].values() for r in v))
    log(f"qualifying, other evidence: qualifying only {qalt['qualifying_only']:.5f}; best with earlier weekends' practice laps {best_fp:.5f}; "
        f"all segments {qalt['segments']['mean']:.5f}; last two segments {qalt['segments']['last2']:.5f}")

    n_src = defaultdict(int)
    for e in ev:
        n_src[e["src"]] += bool(e["delta"])
    out = dict(
        weights=dict(sprint=best["sprint"], long_run=best["long_run"], testing=best["testing"], sprint_quali=qbest["weight"],
                     sprint_dnf=dbest["weight"]),
        retirements=dict(grands_prix_only=drows[0], best=dbest, by_weight=drows),
        method=dict(half_life=HALF_LIFE, first_race_predicted=START + 1, loss="Huber, threshold = the model's clip",
                    sessions={k: int(v) for k, v in n_src.items()}, sprint_qualifying=sum(e["src"] == "sprint" for e in qev)),
        race=dict(grands_prix_only=base, best=dict(best), p_better=p_better, by_source=marg, one_source_at_a_time=alone,
                  earlier_check_from_race_7=ref, grid=rows),
        quali=dict(qualifying_only=qrows[0], best=qbest, p_better=q_better, by_weight=qrows, alternatives=qalt),
    )
    with open(season.VALIDATION, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    build()
