"""Walk-forward check of race-win probabilities over 2026, and the calibration it supports.

Each dry Grand Prix from the fourth onward is predicted from earlier weekends only: race pace with the same
estimator and source weights as validate.py, qualifying over/under-performance carried into race pace as the
live model does, the real starting grid, the same simulator and coupling settings. Result (written to
data/race_calibration.json): the favorite's chances are about right, but the pole-sitter's are too low (the
simulator under-converts poles, as the coupling check also shows), so a pole boost is fitted by log score and
checked leave-one-out.

    python -m f1sim.race_check [n_sims]"""

import sys, json, copy, math, os
import numpy as np
from collections import defaultdict
from . import validate as V, season, model as M, openf1 as o
from .sim import Params, Race
from .run import MODEL
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

base = json.load(open(MODEL))
vw = json.load(open(os.path.join(ROOT, 'data', 'validation.json')))['weights']
k = {"race": 1.0, "sprint": vw["sprint"], "long_run": vw["long_run"], "testing": vw["testing"]}
ev, R = V.race_events()
qev, _ = V.quali_events()
CARRY = True   # qualifying over/under-performance carried into race pace, as in the live model
def expected_quali(j, entry):
    obs, tobs = defaultdict(list), defaultdict(list)
    for e in qev:
        if e['gp'] >= j or e['src'] != 'race' or not e['delta']:
            continue
        w = 0.5 ** ((j - 1 - e['when']) / V.HALF_LIFE)
        per = defaultdict(list)
        for n, v in e['delta'].items():
            obs[n].append((v, w)); per[e['teams'].get(n)].append(v)
        for t, v in per.items():
            tobs[t].append((float(np.mean(v)), w))
    return season.estimate(obs, tobs, entry, 1.0, default=2.0)
races = M.completed_races(2026)
s26 = M._sessions(2026)
clip = 0.8
sim = json.load(open(os.path.join(ROOT, 'data', 'simulation.json')))
tau = sim['mc']['tau']; cp = sim['mc']['coupling']
N_SIM = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 400
rows = []
for j in range(V.START, R):
    r = races[j]
    if r['wet'] >= 0.10:
        continue
    res = r['result']
    winner = next((x['driver_number'] for x in res if x.get('position') == 1), None)
    q = M.quali_for(r['session']['meeting_key'], s26)
    g = o.get('starting_grid', f"session_key={q['session_key']}") if q else []
    if not g and q:
        g = [x for x in o.get('session_result', f"session_key={q['session_key']}") if isinstance(x.get('position'), int)]
    starters = [x['driver_number'] for x in sorted(g, key=lambda x: x['position'])]
    dns = {x['driver_number'] for x in res if x.get('dns')}
    starters = [n for n in starters if n not in dns]
    tgt = next(e for e in ev if e['src'] == 'race' and e['gp'] == j)
    teams = tgt['teams']
    # pace from earlier weekends only (same estimator and weights as validate.walk_forward)
    obs, tobs = defaultdict(list), defaultdict(list)
    for levelled in (False, True):
        prior_obs, prior_tobs = ({n: list(v) for n, v in obs.items()}, {t: list(v) for t, v in tobs.items()}) if levelled else (None, None)
        for e in ev:
            kk = k.get(e['src'], 0.0)
            if e['gp'] >= j or kk <= 0 or not e['delta'] or (e['src'] in ('long_run', 'testing')) != levelled:
                continue
            delta = season.align(e['delta'], season.estimate(prior_obs, prior_tobs, e['teams'], clip)) if levelled else e['delta']
            w = 0.5 ** ((j - 1 - e['when']) / V.HALF_LIFE) * kk
            per = defaultdict(list)
            for n, v in delta.items():
                obs[n].append((v, w)); per[e['teams'].get(n)].append(v)
            for t, v in per.items():
                tobs[t].append((float(np.mean(v)), w))
    entry = {n: teams.get(n) for n in starters if teams.get(n)}
    pred = season.estimate(obs, tobs, entry, clip, default=1.0)
    drv = {d['driver_number']: d for d in o.get('drivers', f"session_key={r['session']['session_key']}")}
    m = copy.deepcopy(base)
    old = {d['number']: d for d in base['drivers']}
    med_sig = float(np.median([d['lap_sigma'] for d in base['drivers']]))
    m['drivers'] = [dict(number=n, code=drv[n]['name_acronym'] if n in drv else str(n), team=entry[n], pace=pred[n], quali=0.0,
                         start=old.get(n, {}).get('start', 0.0), dnf=base['reliability']['field_dnf_rate'], lap_sigma=old.get(n, {}).get('lap_sigma', med_sig))
                    for n in entry]
    order = [n for n in starters if n in entry]
    idx = {d['number']: i for i, d in enumerate(m['drivers'])}
    qz = None
    if CARRY and q:
        eq = expected_quali(j, entry); og = season.quali_gaps(q['session_key'])
        tot = math.hypot(base['quali_form']['team_sd'], base['quali_form']['driver_sd'])
        qz = [float(np.clip((og.get(d['number'], eq[d['number']]) - eq[d['number']]) / tot, -2.5, 2.5)) for d in m['drivers']]
    P = Params(m, overtake_tau=tau, grid=[idx[n] for n in order], rho=cp['rho'], incidents=(cp['inc_p'], cp['inc_mean']), quali_z=qz)
    wins = np.zeros(len(m['drivers']))
    for s in range(N_SIM):
        out = Race(P, np.random.default_rng([j, s])).run()
        if out:
            wins[out['order'][0]] += 1
    pw = wins / wins.sum()
    fav = int(np.argmax(pw))
    pole = idx[order[0]]
    rows.append(dict(gp=r['session']['circuit_short_name'], p_winner=float(pw[idx[winner]]) if winner in idx else None, fav=m['drivers'][fav]['code'],
                     p_fav=float(pw[fav]), fav_won=m['drivers'][fav]['number'] == winner, pole=m['drivers'][pole]['code'], p_pole=float(pw[pole]),
                     pole_won=order[0] == winner, winner=drv[winner]['name_acronym'] if winner in drv else winner,
                     probs={m['drivers'][i]['code']: float(pw[i]) for i in range(len(pw))}))
    x = rows[-1]
    print(f"{x['gp'][:12]:<13} winner {x['winner']:<4} p={x['p_winner']:.2f} | fav {x['fav']} {x['p_fav']:.2f} {'won' if x['fav_won'] else ''} | pole {x['pole']} p={x['p_pole']:.2f} {'won' if x['pole_won'] else ''}", flush=True)

def logscore(b, rs):
    out = []
    for x in rs:
        codes = list(x['probs']); p = np.array([x['probs'][c] for c in codes]) + 1e-3
        p = p * np.exp(b * np.array([c == x['pole'] for c in codes])); p /= p.sum()
        out.append(-math.log(p[codes.index(x['winner'])]) if x['winner'] in codes else math.log(1e3))
    return float(np.mean(out))


betas = [round(v, 2) for v in np.arange(-0.5, 2.01, 0.1)]
best = min(betas, key=lambda b: logscore(b, rows))
loo, loo0 = [], []
for i in range(len(rows)):
    tr = rows[:i] + rows[i + 1:]
    b = min(betas, key=lambda b: logscore(b, tr))
    loo.append(logscore(b, [rows[i]])); loo0.append(logscore(0.0, [rows[i]]))
out = dict(races=len(rows), sims_per_race=N_SIM,
           favorite=dict(stated=float(np.mean([x['p_fav'] for x in rows])), won=int(sum(x['fav_won'] for x in rows))),
           pole=dict(stated=float(np.mean([x['p_pole'] for x in rows])), won=int(sum(x['pole_won'] for x in rows))),
           log_score=logscore(0.0, rows), uniform=math.log(20),
           pole_boost=dict(beta=best, odds_multiplier=math.exp(best), log_score=logscore(best, rows),
                           loo_log_score=float(np.mean(loo)), loo_without=float(np.mean(loo0)), loo_improved=int(sum(a < b for a, b in zip(loo, loo0)))),
           rows=[{k: v for k, v in x.items() if k != 'probs'} for x in rows])
json.dump(out, open(os.path.join(ROOT, 'data', 'race_calibration.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'rows'})
