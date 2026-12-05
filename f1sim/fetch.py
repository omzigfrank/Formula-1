"""Pull everything the model needs from OpenF1 into data/raw (cached; re-runs only fetch what is missing)."""
import sys

from . import openf1 as o

RACE_ENDPOINTS = ["laps", "stints", "pit", "race_control", "session_result", "drivers", "weather"]
ABU_DHABI_CIRCUIT = 70


def season_sessions(year):
    return o.get("sessions", f"year={year}", refresh=(year == 2026))


def fetch_all(log=print):
    s26 = season_sessions(2026)
    for s in s26:
        k, name = s["session_key"], s["session_name"]
        if name in ("Race", "Sprint"):
            for ep in RACE_ENDPOINTS:
                d = o.get(ep, f"session_key={k}")
                log(f"{s['date_start'][:10]} {s['location']:<14} {name:<10} {ep:<15} {len(d)}")
            o.get("starting_grid", f"session_key={k}")
        elif name in ("Qualifying", "Sprint Qualifying"):
            for ep in ("session_result", "starting_grid", "drivers"):
                d = o.get(ep, f"session_key={k}")
                log(f"{s['date_start'][:10]} {s['location']:<14} {name:<10} {ep:<15} {len(d)}")
        elif s["circuit_key"] == ABU_DHABI_CIRCUIT and name.startswith("Practice"):
            for ep in ("laps", "stints", "drivers", "weather"):
                d = o.get(ep, f"session_key={k}", refresh=True) if not o.get(ep, f"session_key={k}") else o.get(ep, f"session_key={k}")
                log(f"{s['date_start'][:10]} {s['location']:<14} {name:<10} {ep:<15} {len(d)}")
    # Yas Marina history (OpenF1 coverage starts in 2023)
    for year in (2023, 2024, 2025):
        for s in season_sessions(year):
            if s["circuit_key"] != ABU_DHABI_CIRCUIT:
                continue
            k, name = s["session_key"], s["session_name"]
            if name == "Race":
                for ep in RACE_ENDPOINTS:
                    d = o.get(ep, f"session_key={k}")
                    log(f"{year} Yas Marina {name:<10} {ep:<15} {len(d)}")
            elif name == "Qualifying":
                d = o.get("session_result", f"session_key={k}")
                log(f"{year} Yas Marina {name:<10} session_result {len(d)}")
    # 2025 races at every other circuit: used only to scale 2025 -> 2026 lap times
    for s in season_sessions(2025):
        if s["session_name"] == "Race":
            for ep in ("laps", "stints", "race_control", "session_result"):
                d = o.get(ep, f"session_key={s['session_key']}")
                log(f"2025 {s['location']:<14} Race {ep:<15} {len(d)}")


if __name__ == "__main__":
    fetch_all()
    print("done", file=sys.stderr)


def fetch_practice(log=print):
    """Classification of every practice session (2025 and 2026) plus 2026 practice entry lists."""
    for year in (2026, 2025):
        for s in season_sessions(year):
            if not s["session_name"].startswith("Practice"):
                continue
            d = o.get("session_result", f"session_key={s['session_key']}")
            log(f"{year} {s['location']:<14} {s['session_name']} result {len(d)}")
            if year == 2026:
                o.get("drivers", f"session_key={s['session_key']}")
            elif s["session_name"] == "Practice 1":
                o.get("drivers", f"session_key={s['session_key']}")
    for s in season_sessions(2025):   # 2025 qualifying results, for the pole-time scaling
        if s["session_name"] == "Qualifying":
            o.get("session_result", f"session_key={s['session_key']}")


# Every 2026 session at lap level: testing, practice, sprint qualifying, sprint, qualifying and race.
ALL_2026 = {
    "Practice": ("session_result", "drivers", "laps", "stints", "pit", "race_control", "weather"),
    "Qualifying": ("session_result", "starting_grid", "drivers", "laps", "stints", "pit", "race_control", "weather"),
    "Race": ("session_result", "starting_grid", "drivers", "laps", "stints", "pit", "race_control", "weather",
             "position", "overtakes"),
}


def fetch_all_2026(log=print):
    """Laps, stints, pit, race control, weather and results for every session run in 2026 (cached)."""
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    n = 0
    for s in season_sessions(2026):
        if s.get("is_cancelled") or datetime.fromisoformat(s["date_end"]) > now:
            continue
        for ep in ALL_2026[s["session_type"]]:
            d = o.get(ep, f"session_key={s['session_key']}")
            n += 1
            log(f"{s['date_start'][:10]} {s['location']:<16} {s['session_name']:<17} {ep:<15} {len(d)}")
            if o.LOCKED[0]:
                log("OpenF1 is locked for a live session; stopping")
                return n
    return n
