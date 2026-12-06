"""One command to bring everything up to date after a session:

    python -m f1sim.update [n_sims]

Refreshes this weekend's sessions from OpenF1, folds every finished practice session (and the real grid
once qualifying is done) into the model, re-runs the Monte Carlo and the session projections, records the
projections of sessions that have not started, scores the ones that have, and rebuilds site/index.html.
Exits with status 2, changing nothing, while OpenF1 is closed for a live session."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

from . import build, h2h, ledger, openf1 as o, run, stats, weekend

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAS = 70
ENDPOINTS = {"Practice 1": ("session_result", "drivers", "laps", "stints"),
             "Practice 2": ("session_result", "drivers", "laps", "stints"),
             "Practice 3": ("session_result", "drivers", "laps", "stints"),
             "Qualifying": ("session_result", "drivers", "starting_grid"),
             "Race": ("session_result", "drivers", "laps", "stints", "pit", "race_control", "starting_grid")}


def refresh(log=print):
    now = datetime.now(timezone.utc)
    sessions = o.get("sessions", "year=2026", refresh=True)
    if o.LOCKED[0]:
        return False
    for s in sessions:
        if s["circuit_key"] != YAS or s["session_name"] not in ENDPOINTS:
            continue
        start, end = datetime.fromisoformat(s["date_start"]), datetime.fromisoformat(s["date_end"])
        if now < start:
            continue
        for ep in ENDPOINTS[s["session_name"]]:
            q = f"session_key={s['session_key']}"
            cached = os.path.exists(o._cache_path(ep, q)) and o.get(ep, q)
            # re-fetch anything empty, and anything from a session that ended in the last 6 hours (late corrections)
            if not cached or now < end + timedelta(hours=6):
                d = o.get(ep, q, refresh=True)
                if o.LOCKED[0]:
                    return False
                log(f"  {s['session_name']:<11} {ep:<15} {len(d)}")
    return True


def main(n_sims=20000):
    before = {k: bool(v.get("actual")) for k, v in ledger._load()["sessions"].items()}
    if not refresh():
        print("OpenF1 is closed to free users while a session is live; run again after it ends.")
        sys.exit(2)
    run.main(n_sims)
    weekend.build()
    ledger.snapshot()
    led = ledger.score()
    h2h.score()
    for kind in ("Practice 2", "Practice 3", "Qualifying"):
        if not led["sessions"].get(kind, {}).get("frozen"):
            h2h.record(h2h.project(kind))
    led = ledger._load()
    for kind, e in led["sessions"].items():
        a = e.get("actual")
        if a and not before.get(kind):
            if kind == "Race":
                txt = (f"Scored. Winner {a['winner']} (I gave {a['p_actual_winner']:.0%}); "
                       f"{a['sc']} safety car(s), {a['vsc']} VSC, {a['red']} red flag(s); {a['classified']} classified.")
            else:
                txt = (f"Scored. Best lap {a['best']:.3f}s by {a['fastest']} ({a['time_error']:+.3f}s against the projection, "
                       f"{'inside' if a['within_range'] else 'outside'} the range); I gave {a['fastest']} {a['p_actual_fastest']:.0%}; "
                       f"running order correlation {a['rank_corr']:.2f}.")
                with open(os.path.join(ROOT, "data", "simulation.json")) as f:
                    pr = json.load(f).get("practice")
                if pr and kind in pr["sessions"]:
                    txt += (f" Folded into the model: race reference lap {pr['ref_lap_before']:.2f}s before practice, now {pr['ref_lap']:.2f}s "
                            f"(from {pr['circuit']['chosen'].replace('Practice ', 'FP')}).")
            ledger.add_note(ledger_label(kind), txt)
    stats.build()
    print("wrote", build.build())


def ledger_label(kind):
    return {"Practice 1": "After FP1", "Practice 2": "After FP2", "Practice 3": "After FP3", "Qualifying": "After qualifying", "Race": "After the race"}[kind]


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
