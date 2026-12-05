"""Qualifying as a knockout session: Q1 (all cars), Q2 (16), Q3 (10), as run in 2026.

Each car has a weekend qualifying pace (season model plus this weekend's practice) and, on top of it, a fresh
draw of lap-to-lap execution in every segment. The size of that segment noise, how much the track speeds up from
segment to segment, and how often a car sets no time are all measured on 2026 qualifying sessions."""
import json
import os
from collections import defaultdict

import numpy as np

from . import openf1 as o
from . import weekend as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "quali_params.json")
YAS = 70


def measure(refresh=False):
    if os.path.exists(OUT) and not refresh:
        with open(OUT) as f:
            return json.load(f)
    fmt, evo12, evo23, changes, no_time, cars, cuts = defaultdict(int), [], [], [], 0, 0, []
    for s in W._sessions(2026):
        if s["session_name"] != "Qualifying" or s["circuit_key"] == YAS or s["date_start"] > "2026-12-04":
            continue
        res = o.get("session_result", f"session_key={s['session_key']}")
        if len(res) < 15:
            continue
        d = {r["driver_number"]: r["duration"] for r in res if isinstance(r.get("duration"), list)}
        seg = [{n: v[k] for n, v in d.items() if len(v) > k and isinstance(v[k], (int, float))} for k in range(3)]
        fmt[tuple(len(x) for x in seg)] += 1
        if not all(seg):
            continue
        best = [min(x.values()) for x in seg]
        evo12.append(best[1] / best[0]); evo23.append(best[2] / best[1])
        gaps = [{n: t / b * 100 - 100 for n, t in x.items()} for x, b in zip(seg, best)]
        for A, B in ((gaps[0], gaps[1]), (gaps[1], gaps[2])):
            ks = [k for k in B if k in A]
            if len(ks) > 5:
                ch = np.array([B[k] - A[k] for k in ks]); ch -= np.median(ch)
                changes += list(ch[np.abs(ch) < 1.5])
        no_time += len(res) - len(seg[0]); cars += len(res)
        srt = [sorted(x.values()) for x in seg]
        if len(srt[0]) >= 20 and len(srt[1]) >= 14 and len(srt[2]) >= 9:
            cuts.append(((srt[0][15] / srt[0][0] - 1) * 100, (srt[1][9] / srt[1][0] - 1) * 100, (srt[2][1] / srt[2][0] - 1) * 100))
    sd_change = float(np.std(changes))
    out = dict(format=[22, 16, 10], formats_seen={str(k): v for k, v in fmt.items()},
               segment_sd=float(sd_change / np.sqrt(2)),   # each segment's own noise; a change between two segments has twice the variance
               evolution_q2_q1=float(np.median(evo12)), evolution_q3_q2=float(np.median(evo23)),
               no_time_rate=no_time / cars if cars else 0.0, sessions=int(sum(fmt.values())), pairs=len(changes),
               # actual cut-off gaps in 2026 (% of the segment's best lap): Q1 P16, Q2 P10, P2 to pole. The knockout
               # simulation's own cut-offs run wider than these (projected gaps too spread out), so times use these.
               cut_actual=[dict(recent_median=float(np.median(np.array(cuts)[-8:, j])), p10=float(np.percentile(np.array(cuts)[:, j], 10)),
                                p90=float(np.percentile(np.array(cuts)[:, j], 90)), n=len(cuts)) for j in range(3)])
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    print(measure(refresh=True))
