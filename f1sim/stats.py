"""Accuracy of this weekend's projections in standard statistical terms, next to the same measures from a
walk-forward test over the 2026 season (each session predicted only from the sessions before it).

Notation (all times in seconds):
  lap time      e = t - t_hat (actual minus projected); z = e / sigma_hat, where sigma_hat is the standard
                deviation implied by the published interval on the side of the miss (a c-level interval of
                half-width h gives sigma_hat = h / z_(1+c)/2); coverage k/n against the nominal level c
  fastest       L = -ln p_hat(actual fastest); skill S = 1 - L / ln N against a uniform guess over N cars
  order         Spearman rho between projected and actual order, 95% CI tanh(atanh rho +/- 1.96 * 1.06 / sqrt(n - 3))
  driver gaps   e_i per driver, relative to the field median: RMSE, median |e|, and the dispersion slope b of actual
                on projected gaps (b < 1: projected gaps too spread out), with a 95% t-interval
  head-to-head  Brier BS = mean (p_i - o_i)^2, skill BSS = 1 - BS / 0.25; hits sum(o) against E = sum(p) with
                SD = sqrt(sum p(1 - p)); hit rate with a 95% Wilson interval"""
import json
import math
import os
from collections import defaultdict
from statistics import NormalDist

import numpy as np

from . import h2h as H
from . import practice
from . import weekend as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "stats.json")
REF = os.path.join(ROOT, "data", "stats_backtest.json")
N01 = NormalDist()
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 15: 2.13,
        20: 2.09, 25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00, 120: 1.98}


def t975(df):
    k = max(k for k in T975 if k <= max(df, 1))
    return T975[k]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_ci(rho, n):
    if n < 5:
        return (None, None)
    se = 1.06 / math.sqrt(n - 3)
    a = math.atanh(max(min(rho, 0.9999), -0.9999))
    return (math.tanh(a - 1.96 * se), math.tanh(a + 1.96 * se))


def coverage_of(p):
    k = (p.get("range_kind") or "").lower()
    if "80%" in k or "10th to 90th" in k:
        return 0.8
    return 0.5   # "middle half" (FP1) and the min-max of three Yas years (FP2) are both ~50% intervals


# ---------------------------------------------------------------- 2026 walk-forward reference
def _walk_forward(kind):
    done = []
    for s in W._sessions(2026):
        if s["session_name"] == kind and s["circuit_key"] != W.YAS and s["date_start"] < "2026-12-04":
            t, g, b, top = W._best_times(s)
            if len(t) >= 15:
                done.append(dict(t=t, g=g, top=top, teams={d["driver_number"]: d["team_name"] for d in W.o.get("drivers", f"session_key={s['session_key']}")}))
    clip = 1.0 if kind == "Qualifying" else 1.2
    logs, rhos, n_eligible = [], [], []
    for i in range(6, len(done)):
        obs = defaultdict(list)
        for j, x in enumerate(done[:i]):
            for n, v in x["g"].items():
                if v is not None:
                    obs[n].append((j, v))
        x = done[i]
        ent = {n: t for n, t in x["teams"].items() if x["g"].get(n) is not None}
        mu, tsd, dsd = W._fit(obs, [d["teams"] for d in done[:i]], i, ent, clip)
        od = W._odds(mu, tsd, dsd, ent, draws=40000, seed=i)
        p = max(od.get(x["top"], 0.0), 1 / 40000)
        logs.append(-math.log(p)); n_eligible.append(len(ent))
        ks = [n for n in ent if n in mu]
        rhos.append(spearman([mu[n] for n in ks], [x["g"][n] for n in ks]))
    L = float(np.mean(logs)); Lu = float(np.mean([math.log(n) for n in n_eligible]))
    return dict(sessions=len(logs), log_score=L, uniform=Lu, skill=1 - L / Lu,
                rho_median=float(np.median(rhos)), rho_q=[float(np.percentile(rhos, 10)), float(np.percentile(rhos, 90))], rhos=rhos)


def _h2h_backtest():
    """The published head-to-head method (shrunk session model averaged with the model-free rate from the previous
    session) replayed on 2026 weekends: FP1 -> FP2, FP2 -> FP3, FP3 -> qualifying."""
    rows = []
    cal = H.calibration()
    for base, target in (("Practice 1", "Practice 2"), ("Practice 2", "Practice 3"), ("Practice 3", "Qualifying")):
        rates = H.model_free(base, target)
        hb = H._history(base)
        done = sorted(H._history(target).items(), key=lambda kv: kv[1]["date"])
        for i in range(4, len(done)):
            obs = defaultdict(list)
            for j, (_, x) in enumerate(done[:i]):
                for n, v in x["g"].items():
                    if v is not None:
                        obs[n].append((j, v))
            mk, x = done[i]
            ent = {n: t for n, t in x["teams"].items() if n in x["t"]}
            mu, tsd, dsd = W._fit(obs, [d["teams"] for _, d in done[:i]], i, ent, 1.0 if target == "Qualifying" else 1.2)
            y = hb.get(mk)
            for a, b in H._pairs(ent, x["t"]):
                pm = 0.5 + cal[target]["shrink"] * (H.Phi((mu[b] - mu[a]) / (math.sqrt(2) * dsd)) - 0.5)
                pf = None
                if y and a in y["t"] and b in y["t"]:
                    m = abs(y["t"][a] - y["t"][b]) / min(y["t"][a], y["t"][b]) * 100
                    r = next(r for r in rates["bins"] if r["lo"] <= m < r["hi"])["rate"]
                    pf = r if y["t"][a] < y["t"][b] else 1 - r
                elif y and (a in y["t"]) != (b in y["t"]):
                    r = rates["sit_out"]["rate"]
                    pf = r if a not in y["t"] else 1 - r
                p = pm if pf is None else (pm + pf) / 2
                o = 1.0 if x["t"][a] < x["t"][b] else 0.0
                if p < 0.5:
                    p, o = 1 - p, 1 - o
                rows.append((p, o))
    p, o = np.array(rows).T
    bins = []
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        m = (p >= lo) & (p < hi)
        k, n = int(o[m].sum()), int(m.sum())
        bins.append(dict(lo=lo, hi=min(hi, 1.0), n=n, p_mean=float(p[m].mean()) if n else None, hit=k / n if n else None, ci=wilson(k, n)))
    bs = float(np.mean((p - o) ** 2))
    return dict(pairs=len(rows), brier=bs, bss=1 - bs / 0.25, hit_rate=float(o.mean()), p_mean=float(p.mean()), bins=bins)


def reference(refresh=False):
    if os.path.exists(REF) and not refresh:
        with open(REF) as f:
            return json.load(f)
    ref = dict(fastest={k: _walk_forward(k) for k in W.KINDS}, h2h=_h2h_backtest(), spread={k: W.spread_slope(k) for k in W.KINDS},
               note="Head-to-head replay uses model-free rates measured on the whole 2026 season, so it is slightly optimistic.")
    with open(REF, "w") as f:
        json.dump(ref, f, indent=1)
    return ref


# ---------------------------------------------------------------- this weekend
def build():
    with open(os.path.join(ROOT, "data", "ledger.json")) as f:
        L = json.load(f)
    ref = reference()
    out = dict(sessions=[], ref=ref)
    zs, cover = [], []
    for kind in ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]:
        e = L["sessions"].get(kind)
        if not e or not e.get("actual"):
            continue
        p, a = e["projection"], e["actual"]
        c = coverage_of(p)
        zq = N01.inv_cdf((1 + c) / 2)
        err = a["best"] - p["time"]
        half = (p["time_hi"] - p["time"]) if err > 0 else (p["time"] - p["time_lo"])
        sigma = half / zq
        z = err / sigma
        inside = p["time_lo"] <= a["best"] <= p["time_hi"]
        zs.append(z); cover.append((inside, c))
        n_cars = len(a["drivers"]) + len(a.get("reserves", []))      # every car that set a time
        pw = max(p["fastest"].get(a["fastest"], 0.0), 1e-4)
        rank = sorted(p["fastest"], key=p["fastest"].get, reverse=True).index(a["fastest"]) + 1 if a["fastest"] in p["fastest"] else None
        short = set(practice.session_today(kind)["short_run"]) if kind.startswith("Practice") and practice.session_today(kind) else set()
        keep = [d for d in a["drivers"] if d["code"] not in short]
        de = np.array([d["err"] for d in keep])
        n = len(de)
        # dispersion slope: actual centred gap (%) regressed on projected centred gap (%); 1 = spread right
        pg = np.array([p["gap"][d["code"]] for d in keep]); pg = pg - np.median(pg)
        ag = pg + de / a["best"] * 100
        X = np.column_stack([np.ones(n), pg]); beta, *_ = np.linalg.lstsq(X, ag, rcond=None)
        res = ag - X @ beta; se = math.sqrt((res ** 2).sum() / (n - 2) / ((pg - pg.mean()) ** 2).sum())
        slope = float(beta[1]); sci = (slope - t975(n - 2) * se, slope + t975(n - 2) * se)
        rho = a["rank_corr"]; nr = len(a["drivers"])
        out["sessions"].append(dict(
            kind=kind, lap=dict(err=err, sigma=sigma, z=z, coverage=c, inside=inside, lo=p["time_lo"], hi=p["time_hi"], proj=p["time"], actual=a["best"]),
            fastest=dict(winner=a["fastest"], p=pw, log=-math.log(pw), uniform=math.log(n_cars), skill=1 + math.log(pw) / math.log(n_cars), rank=rank, n=n_cars),
            order=dict(rho=rho, n=nr, ci=spearman_ci(rho, nr)),
            gaps=dict(n=n, slope=slope, slope_ci=sci, rmse=float(math.sqrt((de ** 2).mean())), mae_median=float(np.median(np.abs(de))), excluded=sorted(short),
                      errs=[dict(code=d["code"], err=d["err"]) for d in a["drivers"]])))
    # pooled lap-time calibration
    if zs:
        zs_ = np.array(zs)
        k = sum(i for i, _ in cover); n = len(cover); exp = sum(c for _, c in cover)
        out["lap_pooled"] = dict(n=n, mean_z=float(zs_.mean()), rms_z=float(math.sqrt((zs_ ** 2).mean())), inside=int(k), expected_inside=exp,
                                 wilson=wilson(k, n))
    # head-to-heads (frozen, scored)
    hh = []
    for kind, e in (L.get("h2h") or {}).items():
        for p in e["pairs"]:
            r = p.get("result")
            if r and r.get("won") is not None:
                hh.append((kind, p["pick"], p["other"], p["p"], 1.0 if r["won"] else 0.0))
    if hh:
        P = np.array([h[3] for h in hh]); O = np.array([h[4] for h in hh])
        bs = float(np.mean((P - O) ** 2)); E = float(P.sum()); SD = float(math.sqrt((P * (1 - P)).sum()))
        out["h2h"] = dict(n=len(hh), hits=int(O.sum()), expected=E, sd=SD, z=(O.sum() - E) / SD if SD else None, brier=bs, bss=1 - bs / 0.25,
                          wilson=wilson(int(O.sum()), len(hh)), picks=[dict(kind=k, pick=a, other=b, p=p, o=o) for k, a, b, p, o in hh])
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    import sys
    if "--refresh" in sys.argv:
        reference(refresh=True)
    s = build()
    for x in s["sessions"]:
        print(x["kind"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x["lap"].items()})
        print("   fastest", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x["fastest"].items()})
        print("   order", x["order"], " gaps", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x["gaps"].items() if k != "errs"})
    print("lap pooled", s.get("lap_pooled"))
    print("h2h", {k: v for k, v in s.get("h2h", {}).items() if k != "picks"})
    r = s["ref"]
    print("ref fastest", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "rhos"} for k, v in r["fastest"].items()})
    print("ref h2h", {k: v for k, v in r["h2h"].items() if k != "bins"}, r["h2h"]["bins"])
