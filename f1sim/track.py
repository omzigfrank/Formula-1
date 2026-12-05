"""Yas Marina geometry from 2025 race location telemetry: racing line, speed profile and pit-lane path."""
import json
import os
from datetime import datetime, timezone

import numpy as np

from . import data, openf1 as o

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "track_yas.json")
RACE_2025 = 9839  # Abu Dhabi GP 2025
REF_DRIVER, REF_LAP, PIT_LAP = 1, 50, 23  # Verstappen: clean lap 50, pitted at the end of lap 23


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _xyz(rows):
    t = np.array([datetime.fromisoformat(r["date"]).timestamp() for r in rows])
    xy = np.array([[r["x"], r["y"]] for r in rows], float) / 10.0  # telemetry unit is 1/10 m
    return t, xy


def build():
    laps = data.race_laps(RACE_2025)
    v = laps[laps.driver_number == REF_DRIVER].set_index("lap_number")
    t0, dur = v.loc[REF_LAP, "t0"], v.loc[REF_LAP, "lap_duration"]
    t, xy = _xyz(o.get("location", f"session_key={RACE_2025}&driver_number={REF_DRIVER}&date>={_iso(t0 - 2)}&date<={_iso(t0 + dur + 2)}"))
    # interpolate the lap onto a fine time grid between the two line crossings
    tg = np.linspace(t0, t0 + dur, 1200)
    x, y = np.interp(tg, t, xy[:, 0]), np.interp(tg, t, xy[:, 1])
    # close the loop exactly (start and end are the same point one lap apart)
    gap = np.array([x[0] - x[-1], y[0] - y[-1]])
    w = np.linspace(0, 1, len(tg))
    x, y = x + gap[0] * w, y + gap[1] * w
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0], np.cumsum(seg)])
    length = s[-1]
    # resample by distance: N points on the centre line + time fraction at each
    N = 600
    sg = np.linspace(0, length, N + 1)
    cx, cy = np.interp(sg, s, x), np.interp(sg, s, y)
    tf = np.interp(sg, s, (tg - t0) / dur)  # time fraction of the lap at each distance step

    # pit lane: follow the in-lap and out-lap, keep the stretch that is off the racing line
    p0, p1 = v.loc[PIT_LAP, "t0"], v.loc[PIT_LAP + 2, "t0"]
    pt, pxy = _xyz(o.get("location", f"session_key={RACE_2025}&driver_number={REF_DRIVER}&date>={_iso(p0 - 2)}&date<={_iso(p1 + 2)}"))
    centre = np.column_stack([cx, cy])
    d2 = ((pxy[:, None, :] - centre[None, :, :]) ** 2).sum(-1)
    dist, near = np.sqrt(d2.min(1)), d2.argmin(1)
    off = dist > 7.0
    idx = np.where(off)[0]
    # longest contiguous off-line run
    runs = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
    run = max(runs, key=len)
    a, b = max(run[0] - 1, 0), min(run[-1] + 1, len(pt) - 1)
    pit_t, pit_xy = pt[a:b + 1], pxy[a:b + 1]
    pseg = np.hypot(*np.diff(pit_xy, axis=0).T)
    ps = np.concatenate([[0], np.cumsum(pseg)])
    speed = np.concatenate([[99], pseg / np.maximum(np.diff(pit_t), 1e-3)])
    stopped = np.where(speed < 1.0)[0]
    box_frac = float(ps[stopped].mean() / ps[-1]) if len(stopped) else 0.5
    M = 120
    pg = np.linspace(0, ps[-1], M + 1)
    out = dict(
        circuit="Yas Marina Circuit", source=f"OpenF1 location, session {RACE_2025}, car {REF_DRIVER}, lap {REF_LAP}",
        length_m=float(length), ref_lap_s=float(dur),
        x=np.round(cx, 1).tolist(), y=np.round(cy, 1).tolist(), tf=np.round(tf, 5).tolist(),
        pit=dict(x=np.round(np.interp(pg, ps, pit_xy[:, 0]), 1).tolist(), y=np.round(np.interp(pg, ps, pit_xy[:, 1]), 1).tolist(),
                 entry_frac=float(near[a] / N), exit_frac=float(near[b] / N), length_m=float(ps[-1]), box_frac=box_frac,
                 lane_time_2025_s=float(pit_t[-1] - pit_t[0])),
    )
    with open(OUT, "w") as f:
        json.dump(out, f)
    return out


def load():
    if not os.path.exists(OUT):
        return build()
    with open(OUT) as f:
        return json.load(f)


if __name__ == "__main__":
    t = build()
    print({k: v for k, v in t.items() if k not in ("x", "y", "tf", "pit")})
    print({k: v for k, v in t["pit"].items() if k not in ("x", "y")})
