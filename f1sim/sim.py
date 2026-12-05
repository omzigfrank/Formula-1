"""Lap-by-lap Monte Carlo race simulator for the Abu Dhabi GP.

Every input comes from data/model.json (see model.py). One call to Race(...).run() is one possible race."""
import math
from itertools import product

import numpy as np

G_MIN = 0.30      # s: closest two cars can cross the line
G_FOLLOW = 0.55   # s: gap a car sits at when it cannot get past
SC_SPACING = 0.9  # s: gap between cars in the safety-car queue at the restart
STRATEGY_TEMP = 2.5  # s: softness of the strategy choice (penalties below are calibrated against it)
MAX_STINT = {"MEDIUM": 34, "HARD": 48}
COMPOUNDS = ("MEDIUM", "HARD")   # SOFT is not modelled (see model.py)


class Params:
    """Static, pre-computed inputs shared by all simulated races."""

    def __init__(self, model, overtake_tau=1.0, grid=None, rho=None, race_noise=1.0, quali_z=None, incidents=(0.0, 10.0),
                 pass_threshold=0.0, quali_seg=None):
        c = model["circuit"]
        self.model = model
        self.laps = c["laps"]
        self.ref = c["ref_lap"]
        self.fuel_per_lap = self.ref * c["fuel_total_pct"] / 100 / self.laps
        self.tyre = {k: (self.ref * v["offset_pct"] / 100, self.ref * v["deg_pct"] / 100) for k, v in c["tyre"].items()}
        self.pit_in, self.pit_out = c["pit_in_loss"], c["pit_out_loss"]
        self.stop_ref = c["pit_stop_median_2025"]
        self.pit_loss = self.pit_in + self.pit_out
        self.lap1_extra = c["lap1_extra"]
        self.tau = overtake_tau
        self.pass_threshold = pass_threshold   # s/lap of pace advantage needed before a pass becomes possible
        self.drivers = model["drivers"]
        self.n = len(self.drivers)
        self.codes = [d["code"] for d in self.drivers]
        self.teams = sorted({d["team"] for d in self.drivers})
        self.team_idx = np.array([self.teams.index(d["team"]) for d in self.drivers])
        self.pace = np.array([d["pace"] for d in self.drivers])
        self.quali = np.array([d["quali"] for d in self.drivers])
        self.startp = np.array([d["start"] for d in self.drivers])
        self.dnf = np.array([d["dnf"] for d in self.drivers])
        self.sigma = np.array([d["lap_sigma"] for d in self.drivers]) / 100 * self.ref * 0.75
        self.form, self.qform = model["form"], model["quali_form"]
        # quali-race coupling: rho = share of a weekend's form that shows up in both sessions,
        # race_noise scales the part of race form that is independent of qualifying (calibrated in run.py)
        self.rho = model.get("form_quali_corr", 0.5) if rho is None else rho
        self.race_noise = race_noise
        self.tails = model.get("tails", {})
        # knockout qualifying (Q1/Q2/Q3) with fresh lap-to-lap noise in each segment; the weekend-form part of the
        # driver spread is reduced so the total spread of a single segment stays as measured
        self.qseg = quali_seg
        if quali_seg:
            self.q_seg_sd = quali_seg["segment_sd"]
        self.inc_p, self.inc_mean = incidents   # one-off time losses (spin, off, damage, penalty): chance per car, mean seconds
        self.quali_z = quali_z   # with a real grid: each driver's standardised qualifying over/under-performance
        self.start_gaps = model["start"]["lap1_gap_by_pos"]
        self.rel = model["reliability"]
        nz = model["neutralisation"]
        self.nz = nz
        self.sc_ratio, self.vsc_ratio = nz["sc_lap_ratio"], nz["vsc_lap_ratio"]
        # pit loss when the field is neutralised: pit-lane time is fixed, the track alongside is slower
        lane = model["pit_lane_time"]
        track_equiv = lane - self.pit_loss
        self.pit_loss_sc = max(6.0, lane - track_equiv * self.sc_ratio)
        self.pit_loss_vsc = max(8.0, lane - track_equiv * self.vsc_ratio)
        pit = model["pit"]
        self.stop_med = np.array([pit["teams"].get(d["team"], {}).get("median", pit["field_median"]) for d in self.drivers])
        self.stop_slow = np.array([pit["teams"].get(d["team"], {}).get("slow_rate", 0.05) for d in self.drivers])
        self.stop_sd, self.slow_extra = pit["normal_sd"], pit["slow_extra"] or [4.0]
        self.fixed_grid = grid  # list of driver indices in grid order, when the real grid is known
        self.strategies = self._strategy_table()
        ct = model.get("coupling_targets") or {}
        # share of starts the pole-sitter led after lap 1 (Grand Prix and sprint starts when the model has both)
        keep = (ct.get("pole_led_lap1_starts", ct["pole_led_lap1"]) / ct.get("starts", ct["races"])) if ct.get("races") else 0.6
        self.start_front, self.start_back = self._calibrate_start_sd(model["start"]["delta_sd"], keep)

    # -- tyre / strategy ------------------------------------------------------------------------
    def stint_cost(self, comp, m):
        off, deg = self.tyre[comp]
        return m * off + deg * m * (m - 1) / 2

    def _best_plans(self, tyre, extra_stop_pen=0.0, hard_start_pen=0.0):
        """Fastest pit laps for every legal compound sequence under a given tyre model."""
        N, loss = self.laps, self.pit_loss

        def cost(c, m):
            off, deg = tyre[c]
            return m * off + deg * m * (m - 1) / 2
        out = []
        for seq in list(product(COMPOUNDS, repeat=2)) + list(product(COMPOUNDS, repeat=3)):
            if len(set(seq)) < 2:
                continue
            best = None
            if len(seq) == 2:
                for a in range(6, N - 5):
                    if a > MAX_STINT[seq[0]] or N - a > MAX_STINT[seq[1]]:
                        continue
                    c = cost(seq[0], a) + cost(seq[1], N - a) + loss
                    if best is None or c < best[0]:
                        best = (c, (a,))
            else:
                for a in range(6, N - 11):
                    for b in range(a + 6, N - 5):
                        if a > MAX_STINT[seq[0]] or b - a > MAX_STINT[seq[1]] or N - b > MAX_STINT[seq[2]]:
                            continue
                        c = cost(seq[0], a) + cost(seq[1], b - a) + cost(seq[2], N - b) + 2 * loss + extra_stop_pen
                        if best is None or c < best[0]:
                            best = (c, (a, b))
            if best:
                out.append(dict(seq=seq, cost=best[0] + (hard_start_pen if seq[0] == "HARD" else 0.0), stops=best[1]))
        out.sort(key=lambda s: s["cost"])
        base = out[0]["cost"]
        w = np.array([math.exp(-(s["cost"] - base) / STRATEGY_TEMP) for s in out])
        for s, wi in zip(out, w / w.sum()):
            s["p"] = float(wi)
            s["delta"] = s["cost"] - base
        return out

    def _strategy_table(self):
        """Strategy menu for 2026, with team preferences calibrated on what teams actually did at Yas in 2025.

        Three numbers are fitted so the 2025 tyre model reproduces the 2025 race: how much teams dislike an
        extra stop, how much they dislike starting on the HARD, and how much earlier than the theoretical
        optimum MEDIUM starters make their first stop (undercut pressure)."""
        c = self.model["circuit"]
        ref25 = c["ref_lap_2025"]
        tyre25 = {k: (ref25 * c["tyre"][k]["yas25_offset_pct"] / 100, ref25 * c["tyre"][k]["yas25_deg_pct"] / 100) for k in COMPOUNDS}
        actual = [v for v in c["strategies_2025"].values() if v and v[0][0] in COMPOUNDS and v[-1][2] >= self.laps - 2]
        two_stop = float(np.mean([len(v) >= 3 for v in actual]))
        hard_start = float(np.mean([v[0][0] == "HARD" for v in actual]))
        first_m = float(np.median([v[0][2] for v in actual if v[0][0] == "MEDIUM" and len(v) >= 2]))
        ep = hp = 0.0
        for _ in range(12):   # coordinate bisection on the two penalties
            lo, hi = -20.0, 40.0
            for _ in range(24):
                ep = (lo + hi) / 2
                t = self._best_plans(tyre25, ep, hp)
                if sum(x["p"] for x in t if len(x["seq"]) == 3) > two_stop: lo = ep
                else: hi = ep
            lo, hi = -20.0, 40.0
            for _ in range(24):
                hp = (lo + hi) / 2
                t = self._best_plans(tyre25, ep, hp)
                if sum(x["p"] for x in t if x["seq"][0] == "HARD") > hard_start: lo = hp
                else: hi = hp
        t25 = self._best_plans(tyre25, ep, hp)
        opt_m = next(x["stops"][0] for x in t25 if x["seq"] == ("MEDIUM", "HARD"))
        self.strategy_fit = dict(two_stop_share_2025=two_stop, hard_start_share_2025=hard_start, first_stop_medium_2025=first_m,
                                 model_optimum_2025=opt_m, undercut_bias=first_m - opt_m, extra_stop_penalty=ep, hard_start_penalty=hp,
                                 cars=len(actual))
        out = self._best_plans(self.tyre, ep, hp)
        bias = int(round(first_m - opt_m))
        for s in out:
            if s["seq"][0] == "MEDIUM":
                st = list(s["stops"])
                st[0] = max(8, st[0] + bias)
                s["stops"] = tuple(st)
        return out

    def start_sd(self, slot):
        """Spread of the launch, in grid places: small at the front, larger in the pack."""
        return self.start_front + (self.start_back - self.start_front) * min(1.0, slot / 9.0)

    def _calibrate_start_sd(self, target_sd, target_keep):
        """Fit the launch spread at the front and in the pack to two facts from 2026 starts: how often the
        pole-sitter still leads after lap 1, and the overall spread of lap-1 position changes."""
        rng = np.random.default_rng(7)
        n = self.n
        base = np.arange(1, n + 1, dtype=float)
        z = rng.normal(0, 1, (3000, n))
        best = (9e9, 0.6, 2.5)
        for sf in np.arange(0.2, 2.01, 0.1):
            for sb in np.arange(1.0, 5.01, 0.25):
                sd = sf + (sb - sf) * np.minimum(1.0, np.arange(n) / 9.0)
                order = np.argsort(base[None, :] + z * sd[None, :], axis=1)
                pos = np.empty_like(order); np.put_along_axis(pos, order, np.arange(1, n + 1)[None, :].repeat(len(z), 0), axis=1)
                ch = np.clip(pos - base[None, :], -6, 6)
                err = ((order[:, 0] == 0).mean() - target_keep) ** 2 * 25 + (ch.std() - target_sd) ** 2
                if err < best[0]:
                    best = (err, float(sf), float(sb))
        return best[1], best[2]


def simulate_qualifying(P, rng, seg):
    """One qualifying session: weekend form as in the race's grid draw, then Q1 (all), Q2 (n - 6), Q3 (10), each with
    its own lap-to-lap noise. Returns the grid (driver indices, pole first) and the cut-off gaps in % of a lap."""
    n, nt = P.n, len(P.teams)
    a, c = math.sqrt(P.rho), math.sqrt(1 - P.rho)
    ts, ds = rng.normal(0, 1, nt), rng.normal(0, 1, n)
    sd = seg["segment_sd"]
    dsd = math.sqrt(max(P.qform["driver_sd"] ** 2 - sd ** 2, 0.0))
    q = (P.quali + P.qform["team_sd"] * (a * ts + c * rng.normal(0, 1, nt))[P.team_idx] + dsd * (a * ds + c * rng.normal(0, 1, n)))
    tq = P.tails.get("quali")
    if tq and tq["excess"]:
        bad = rng.random(n) < tq["p"]
        q = q + bad * rng.choice(tq["excess"], n)
    n2, n3 = n - 6, 10
    g1 = q + rng.normal(0, sd, n); o1 = np.argsort(g1)
    g2 = q[o1[:n2]] + rng.normal(0, sd, n2); o2 = o1[:n2][np.argsort(g2)]
    g3 = q[o2[:n3]] + rng.normal(0, sd, n3); o3 = o2[:n3][np.argsort(g3)]
    s1, s2, s3 = np.sort(g1), np.sort(g2), np.sort(g3)
    return list(o3) + list(o2[n3:]) + list(o1[n2:]), (float(s1[n2 - 1] - s1[0]), float(s2[n3 - 1] - s2[0]), float(s3[1] - s3[0]))


class Race:
    def __init__(self, P, rng, record=False):
        self.P, self.rng, self.record = P, rng, record

    def run(self):
        P, rng = self.P, self.rng
        n, N = P.n, P.laps
        # --- weekend form and grid -------------------------------------------------------------
        nt = len(P.teams)
        a, c = math.sqrt(P.rho), math.sqrt(1 - P.rho)      # shared and session-specific shares of form
        if P.fixed_grid is not None:
            grid = list(P.fixed_grid)
            # qualifying has happened: carry each driver's actual over/under-performance into the race
            z = np.zeros(n) if P.quali_z is None else np.asarray(P.quali_z, float)
            tot = math.hypot(P.form["team_sd"], P.form["driver_sd"])
            e = P.form["team_sd"] * rng.normal(0, 1, nt)[P.team_idx] + P.form["driver_sd"] * rng.normal(0, 1, n)
            pace = P.pace + P.rho * z * tot + math.sqrt(1 - P.rho ** 2) * P.race_noise * e
        else:
            ts, ds = rng.normal(0, 1, nt), rng.normal(0, 1, n)   # weekend form shared by qualifying and race
            q = (P.quali + P.qform["team_sd"] * (a * ts + c * rng.normal(0, 1, nt))[P.team_idx]
                 + P.qform["driver_sd"] * (a * ds + c * rng.normal(0, 1, n)))
            if P.qseg:
                dsd = math.sqrt(max(P.qform["driver_sd"] ** 2 - P.q_seg_sd ** 2, 0.0))
                q = (P.quali + P.qform["team_sd"] * (a * ts + c * rng.normal(0, 1, nt))[P.team_idx]
                     + dsd * (a * ds + c * rng.normal(0, 1, n)))
            tq = P.tails.get("quali")
            if tq and tq["excess"]:   # bad qualifying (crash, traffic, no lap): starts out of position, race pace unaffected
                bad = rng.random(n) < tq["p"]
                q = q + bad * rng.choice(tq["excess"], n)
            if P.qseg:
                n2, n3 = n - 6, 10
                g1 = q + rng.normal(0, P.q_seg_sd, n)
                o1 = np.argsort(g1)
                g2 = q[o1[:n2]] + rng.normal(0, P.q_seg_sd, n2)
                o2 = o1[:n2][np.argsort(g2)]
                g3 = q[o2[:n3]] + rng.normal(0, P.q_seg_sd, n3)
                o3 = o2[:n3][np.argsort(g3)]
                grid = list(o3) + list(o2[n3:]) + list(o1[n2:])
                s1, s2, s3 = np.sort(g1), np.sort(g2), np.sort(g3)
                self.q_cut = (float(s1[n2 - 1] - s1[0]), float(s2[n3 - 1] - s2[0]), float(s3[1] - s3[0]))   # % gaps: Q1 cut, Q2 cut, P2 to pole
            else:
                grid = list(np.argsort(q))
            pace = (P.pace + P.form["team_sd"] * (a * ts + c * P.race_noise * rng.normal(0, 1, nt))[P.team_idx]
                    + P.form["driver_sd"] * (a * ds + c * P.race_noise * rng.normal(0, 1, n)))
        tr = P.tails.get("race")
        if tr and tr["excess"]:       # bad race day (damage, penalty, set-up miss): slower all afternoon
            bad = rng.random(n) < tr["p"]
            pace = pace + bad * rng.choice(tr["excess"], n)
        base_lap = P.ref * (1 + pace / 100)

        # --- strategy -----------------------------------------------------------------------------
        probs = np.array([s["p"] for s in P.strategies])
        plan = [None] * n            # remaining planned stops: list of [lap, compound]
        comp = [None] * n
        used = [set() for _ in range(n)]
        picks = rng.choice(len(P.strategies), size=n, p=probs)
        taken = {}
        for gi, i in enumerate(grid):
            k = int(picks[i])
            # teams tend to split strategies between their two cars
            if taken.get(P.team_idx[i]) == k and rng.random() < 0.35:
                k = int(rng.choice(len(P.strategies), p=probs))
            taken[P.team_idx[i]] = k
            s = P.strategies[k]
            stops = [int(np.clip(L + round(rng.normal(0, 2.2)), 4, N - 4)) for L in s["stops"]]
            stops = sorted(stops)
            if len(stops) == 2 and stops[1] - stops[0] < 5:
                stops[1] = min(N - 4, stops[0] + 5)
            comp[i] = s["seq"][0]
            used[i].add(comp[i])
            plan[i] = [[L, c] for L, c in zip(stops, s["seq"][1:])]
        age = [0] * n

        # --- retirements and neutralisations -------------------------------------------------------
        dnf_lap = [None] * n
        dnf_frac = [0.0] * n
        events = []     # dicts: kind, lap (incident lap), cause
        nz = P.nz
        for i in range(n):
            if rng.random() < P.dnf[i]:
                if rng.random() < P.rel["lap1_share"]:
                    L = 1
                else:
                    f = P.rel["dnf_frac"][int(rng.integers(len(P.rel["dnf_frac"])))] if P.rel["dnf_frac"] else rng.random()
                    L = int(np.clip(math.ceil(f * N + rng.uniform(-1, 1)), 2, N))
                dnf_lap[i], dnf_frac[i] = L, float(rng.uniform(0.1, 0.9))
                u = rng.random()
                pg = nz["p_given_dnf"]
                if u < pg["RED"]:
                    events.append(dict(kind="RED", lap=L, cause=i))
                elif u < pg["RED"] + pg["SC"]:
                    events.append(dict(kind="SC", lap=L, cause=i))
                elif u < pg["RED"] + pg["SC"] + pg["VSC"]:
                    events.append(dict(kind="VSC", lap=L, cause=i))
        for kind in ("SC", "VSC", "RED"):
            for _ in range(rng.poisson(nz["independent_rate"][kind])):
                events.append(dict(kind=kind, lap=int(rng.integers(2, N - 1)), cause=None))
        events.sort(key=lambda e: (e["lap"], {"RED": 0, "SC": 1, "VSC": 2}[e["kind"]]))
        incident = {}
        for i in range(n):
            if P.inc_p and rng.random() < P.inc_p:
                incident[(i, int(rng.integers(2, N + 1)))] = float(rng.exponential(P.inc_mean))
        status = ["GREEN"] * (N + 2)   # status[lap] for lap 1..N
        deploy = {}                    # lap at whose end cars may pit under the neutralisation
        red_after = set()              # laps after which the race is stopped and restarted
        periods = []
        for e in events:
            L = e["lap"]
            if L >= N or status[min(L + 1, N)] != "GREEN" or L in red_after:
                continue  # too late to matter / already neutralised
            if e["kind"] == "RED":
                status[L] = "RED" if status[L] == "GREEN" else status[L]
                red_after.add(L)
                periods.append(dict(kind="RED", lap0=L, lap1=L, cause=e["cause"]))
            elif e["kind"] == "SC":
                ln = nz["sc_laps"][int(rng.integers(len(nz["sc_laps"])))] if nz["sc_laps"] else 4
                full = max(1, ln - 1)
                last = min(N, L + full)
                for k in range(L + 1, last + 1):
                    status[k] = "SC"
                deploy[L] = "SC"
                periods.append(dict(kind="SC", lap0=L, lap1=last, cause=e["cause"]))
            else:
                ln = nz["vsc_laps"][int(rng.integers(len(nz["vsc_laps"])))] if nz["vsc_laps"] else 2
                full = max(1, ln - 1)
                last = min(N, L + full)
                for k in range(L + 1, last + 1):
                    status[k] = "VSC"
                deploy[L] = "VSC"
                periods.append(dict(kind="VSC", lap0=L, lap1=last, cause=e["cause"]))

        # --- state ---------------------------------------------------------------------------------
        T = [0.0] * n                       # cumulative race time at the end of the last completed lap
        alive = [True] * n
        hist_T = [[] for _ in range(n)]
        hist_comp = [[] for _ in range(n)]
        hist_age = [[] for _ in range(n)]
        pits = [[] for _ in range(n)]       # (in-lap, stop seconds, new compound, under)
        pitting_out = [0.0] * n             # extra time to add on the out-lap
        passes = []
        noise = rng.normal(0, 1, (N + 1, n))

        def free_lap(i, lap):
            off, deg = P.tyre[comp[i]]
            return base_lap[i] + P.fuel_per_lap * lap + off + deg * age[i] + noise[lap][i] * P.sigma[i] + incident.get((i, lap), 0.0)

        def do_stop(i, lap, new_comp, under):
            stop = max(1.8, P.stop_med[i] + rng.normal(0, P.stop_sd))
            if rng.random() < P.stop_slow[i]:
                stop += P.slow_extra[int(rng.integers(len(P.slow_extra)))]
            loss = {"GREEN": P.pit_loss, "SC": P.pit_loss_sc, "VSC": P.pit_loss_vsc}[under]
            pitting_out[i] = loss - P.pit_in + (stop - P.stop_ref)
            pits[i].append(dict(lap=lap, stop=round(stop, 1), comp=new_comp, under=under))
            comp[i] = new_comp
            used[i].add(new_comp)
            age[i] = -1   # becomes 0 on the out-lap
            return P.pit_in

        def next_compound(i, remaining):
            if len(used[i]) < 2:
                for c in ("HARD", "MEDIUM"):
                    if c not in used[i] and remaining <= MAX_STINT[c]:
                        return c
            return "MEDIUM" if remaining <= 28 else "HARD"

        # --- lap 1: standing start -----------------------------------------------------------------
        def standing_start(order_in, lap, t_base):
            score = [g + 1 + P.startp[i] + rng.normal(0, P.start_sd(g)) for g, i in enumerate(order_in)]
            order = [i for _, i in sorted(zip(score, order_in))]
            lead = order[0]
            if lap == 1:
                self.lap1_leader = lead
            lead_t = free_lap(lead, lap) + P.lap1_extra
            for pos, i in enumerate(order):
                gap = P.start_gaps[min(pos, len(P.start_gaps) - 1)]
                T[i] = t_base + lead_t + gap + abs(rng.normal(0, 0.12)) * (pos > 0)
            # keep the order strictly consistent
            for a, b in zip(order, order[1:]):
                if T[b] < T[a] + G_MIN:
                    T[b] = T[a] + G_MIN

        for i in range(n):
            if dnf_lap[i] == 1:
                alive[i] = False
        standing_start([i for i in grid if alive[i]], 1, 0.0)
        for i in range(n):
            if alive[i]:
                hist_T[i].append(T[i]); hist_comp[i].append(comp[i]); hist_age[i].append(0)
                age[i] = 1
        # pit at the end of lap 1 if a neutralisation started on lap 1 is handled by the generic code below
        restart_gap = None

        for lap in range(2, N + 1):
            st = status[lap]
            prev = lap - 1
            # ---- pit decisions at the end of the previous lap -----------------------------------
            under = deploy.get(prev) or (st if st in ("SC", "VSC") and status[prev] == st else None)
            order_prev = sorted((i for i in range(n) if alive[i]), key=lambda i: T[i])
            in_loss = {}
            team_box = {}
            remaining = N - prev
            for pos, i in enumerate(order_prev):
                if prev in red_after:
                    break   # race is being stopped: everyone files into the pit lane, tyres are changed there
                want, newc, u = False, None, "GREEN"
                if plan[i] and plan[i][0][0] <= prev:
                    want, newc = True, plan[i][0][1]
                elif under == "SC" and prev >= 2 and remaining >= 3 and not (pits[i] and pits[i][-1]["lap"] >= prev - 2):
                    if plan[i]:
                        nc = plan[i][0][1]
                        if remaining <= MAX_STINT[nc] or len(plan[i]) > 1:
                            want, newc = True, nc
                        elif rng.random() < 0.5 and age[i] >= 5:
                            want, newc = True, nc
                            plan[i].append([prev + max(6, remaining // 2), next_compound(i, remaining // 2)])
                    elif age[i] >= 12 and remaining <= 26 and rng.random() < (0.25 if pos < 3 else 0.6):
                        want, newc = True, next_compound(i, remaining)
                elif under == "VSC" and plan[i] and plan[i][0][0] - prev <= 8 and remaining <= MAX_STINT[plan[i][0][1]] and rng.random() < 0.8:
                    want, newc = True, plan[i][0][1]
                if want:
                    if plan[i] and (plan[i][0][1] == newc):
                        plan[i].pop(0)
                    u = under or "GREEN"
                    extra = do_stop(i, prev, newc, u)
                    # double stack: second car of a team queues behind the first
                    tm = P.team_idx[i]
                    if tm in team_box and u == "SC" and T[i] - team_box[tm] < 5:
                        pitting_out[i] += 5 - (T[i] - team_box[tm])
                    team_box[tm] = T[i]
                    T[i] += extra
                    hist_T[i][-1] = T[i]
            # final-compound rule: must have used two dry compounds
            if remaining == 1:
                for i in order_prev:
                    if len(used[i]) < 2 and not plan[i]:
                        extra = do_stop(i, prev, next_compound(i, 1), "GREEN")
                        T[i] += extra; hist_T[i][-1] = T[i]

            # ---- red flag: race stopped at the end of the previous lap, standing restart -----------
            if prev in red_after:
                order = sorted((i for i in range(n) if alive[i]), key=lambda i: T[i])
                t_stop = max(T[i] for i in order)
                for i in order:
                    T[i] = t_stop
                    hist_T[i][-1] = t_stop
                    c = next_compound(i, N - prev)   # free tyre change during the stoppage
                    if c != comp[i] or age[i] > 3:
                        comp[i] = c; used[i].add(c); age[i] = 0
                    pitting_out[i] = 0.0
                    rem = N - prev
                    if rem > MAX_STINT[comp[i]] or (len(used[i]) < 2 and rem > 2):
                        other = next((x for x in ("HARD", "MEDIUM") if x not in used[i]), "MEDIUM")
                        plan[i] = [[prev + max(2, round(rem * 0.5)), other]]
                    else:
                        plan[i] = []
                for i in order:
                    if dnf_lap[i] == lap:
                        alive[i] = False
                for p in periods:
                    if p["kind"] == "RED" and p["lap0"] == prev:
                        p["grid"] = [i for i in order if alive[i]]
                standing_start([i for i in order if alive[i]], lap, t_stop)
                for i in order:
                    if alive[i]:
                        hist_T[i].append(T[i]); hist_comp[i].append(comp[i]); hist_age[i].append(age[i]); age[i] += 1
                continue

            # ---- retirements during this lap --------------------------------------------------------
            for i in range(n):
                if alive[i] and dnf_lap[i] == lap:
                    alive[i] = False
            cars = [i for i in range(n) if alive[i]]
            for i in cars:
                age[i] += 1 if age[i] < 0 else 0
            # physical order early in the lap (cars leaving the pits rejoin behind those who went by)
            cars.sort(key=lambda i: T[i] + pitting_out[i])

            if st == "SC":
                sc_lap = P.ref * P.sc_ratio
                catch = sc_lap * 0.82
                prev_T = None
                for i in cars:
                    if prev_T is None:
                        t_end = T[i] + sc_lap + pitting_out[i]
                    else:
                        t_end = max(prev_T + SC_SPACING, T[i] + catch + pitting_out[i])
                    T[i] = t_end; prev_T = t_end
            elif st == "VSC":
                done = []
                for i in cars:
                    t_end = T[i] + free_lap(i, lap) * P.vsc_ratio + pitting_out[i]
                    if done and t_end < T[done[-1]] + G_MIN:
                        t_end = T[done[-1]] + G_MIN
                    T[i] = t_end; done.append(i)
            else:
                restart = status[prev] == "SC"
                done = []       # cars in finishing order of this lap
                fl = {}
                for i in cars:
                    f = free_lap(i, lap)
                    if restart:
                        f += abs(rng.normal(0, 0.35))
                    fl[i] = f
                    cur = T[i] + f + pitting_out[i]
                    pos = len(done)
                    while pos > 0:
                        a = done[pos - 1]
                        if cur >= T[a] + G_MIN:
                            break
                        adv = fl[a] - f - P.pass_threshold
                        p = 1 - math.exp(-adv / P.tau) if adv > 0 else 0.01
                        if pitting_out[a] > 0 and pitting_out[i] == 0:
                            p = max(p, 0.85)   # car ahead is just out of the pits on cold tyres / merged alongside
                        if rng.random() < p:
                            cur += 0.15
                            pos -= 1
                            if self.record:
                                passes.append((lap, i, a))
                        else:
                            cur = T[a] + G_FOLLOW
                            break
                    done.insert(pos, i)
                    T[i] = cur
                    for k in range(pos + 1, len(done)):
                        b, a = done[k], done[k - 1]
                        if T[b] < T[a] + G_MIN:
                            T[b] = T[a] + G_MIN + 0.1
                        else:
                            break
            for i in cars:
                pitting_out[i] = 0.0
                hist_T[i].append(T[i]); hist_comp[i].append(comp[i]); hist_age[i].append(max(age[i], 0))
                age[i] += 1

        # --- classification ---------------------------------------------------------------------------
        finishers = [i for i in range(n) if len(hist_T[i]) == N]
        if not finishers:
            return None
        t_win = min(hist_T[i][-1] for i in finishers)
        laps_done, t_fin = [0] * n, [0.0] * n
        for i in range(n):
            h = hist_T[i]
            if not h:
                continue
            if dnf_lap[i] is not None:
                laps_done[i], t_fin[i] = len(h), h[-1]
                continue
            k = next((k for k, t in enumerate(h) if t >= t_win), len(h) - 1)
            laps_done[i], t_fin[i] = k + 1, h[k]
        running = [i for i in range(n) if dnf_lap[i] is None]
        retired = [i for i in range(n) if dnf_lap[i] is not None]
        order = sorted(running, key=lambda i: (-laps_done[i], t_fin[i])) + sorted(retired, key=lambda i: (-laps_done[i], t_fin[i]))
        res = dict(order=order, grid=grid, t_win=t_win, laps_done=laps_done, lap1_leader=getattr(self, "lap1_leader", None), q_cut=getattr(self, "q_cut", None), dnf=[i for i in range(n) if dnf_lap[i] is not None],
                   n_sc=sum(p["kind"] == "SC" for p in periods), n_vsc=sum(p["kind"] == "VSC" for p in periods),
                   n_red=sum(p["kind"] == "RED" for p in periods), stops=[len(p) for p in pits])
        if self.record:
            res.update(hist_T=hist_T, hist_comp=hist_comp, hist_age=hist_age, pits=pits, periods=periods, status=status[1:N + 1],
                       dnf_lap=dnf_lap, dnf_frac=dnf_frac, t_fin=t_fin, passes=passes, pace=pace.tolist(),
                       incidents=[(i, lap, loss) for (i, lap), loss in incident.items() if status[lap] == "GREEN" and len(hist_T[i]) >= lap],
                       start_comp=[h[0] if h else comp[i] for i, h in enumerate(hist_comp)])
        return res
