# Formula-1

Race simulation for the **2026 Abu Dhabi Grand Prix** (Yas Marina, 58 laps), built from this season's
[OpenF1](https://openf1.org) timing data.

Open `site/index.html` in a browser: it plays the whole race on a circuit map with a live timing tower,
tyres, pit stops, retirements, safety cars, virtual safety cars and red flags, and shows what 20,000
simulated races say about the odds.

## Keep it current during the weekend

```bash
python -m f1sim.update     # after each session: refresh, fold it in, re-run, score, rebuild
```

`data/ledger.json` keeps the last projection published before each session and scores it once the session
is run; the page's projection scorecard is drawn from it. OpenF1 is closed to free users while a session is
live, so run the update after the session ends.

## Run it

```bash
python -m f1sim            # fetch (cached) -> source weights -> model -> 20,000 races -> site/index.html
python -m f1sim 5000       # fewer simulations
```

Needs Python 3.11+ with `numpy` and `pandas`. The first run downloads about 1,200 API responses at the
free-tier rate limit (roughly 45 minutes); later runs use `data/raw/`.

Once Saturday's qualifying is in OpenF1, a re-run picks up the real grid automatically instead of
simulating it.

## How it works

| Step | File | What it does |
|---|---|---|
| Fetch | `f1sim/fetch.py`, `f1sim/openf1.py` | Laps, stints, pit stops, race control, weather and results for every 2026 session (test days, practice, sprint qualifying, sprints, qualifying, races), Yas Marina 2023-25, and 2025 races for the 2025 to 2026 scaling |
| Sources | `f1sim/season.py`, `f1sim/validate.py` | Turns sprints, sprint qualifying, practice long runs and test days into evidence, and sets how much each counts against a Grand Prix by predicting every Grand Prix of 2026 from the weekends before it (`data/validation.json`) |
| Track | `f1sim/track.py` | Racing line, speed profile and pit-lane path from 2025 location telemetry |
| Model | `f1sim/model.py` | Per-race regression (driver, fuel, compound, tyre age); recency-weighted pace; qualifying pace; start performance; reliability; safety car, VSC and red-flag rates; pit-stop times; tyre degradation and pit loss at Yas |
| Simulate | `f1sim/sim.py` | Lap-by-lap race: strategy, overtaking, retirements, neutralisations, restarts |
| Practice | `f1sim/practice.py` | Folds each finished practice session into the model: circuit lap-time ratio, tire-corrected form carried into later sessions, qualifying and race at rates fitted on 2026 weekends, and tire wear from this weekend's long runs |
| Ledger | `f1sim/ledger.py`, `f1sim/update.py` | Freezes each session's projection at its start, scores it against the result, and runs the whole update in one command |
| Qualifying | `f1sim/quali.py`, `sim.simulate_qualifying` | Q1/Q2/Q3 knockout with per-segment lap noise and track evolution measured on 2026 qualifying; pole, front-row, Q3 and knockout odds, cut-off times |
| Race check | `f1sim/race_check.py` | Replays the race model walk-forward on 2026 Grands Prix from their real grids; fits the pole-sitter calibration applied to the race-win odds |
| Accuracy | `f1sim/stats.py` | Standard error measures for every scored session (z-scores, interval coverage, log score and skill, Spearman ρ with CI, dispersion slope, Brier score), next to a walk-forward replay of the same method over 2026 |
| Weekend | `f1sim/weekend.py` | Projected fastest driver and lap time for FP1, FP2, FP3 and qualifying |
| Monte Carlo | `f1sim/run.py` | 20,000 races, odds, and one representative race per pattern (green, VSC, safety car, red flag) |
| Page | `viewer/template.html`, `f1sim/build.py` | Self-contained animated viewer |

Calibrations that are fitted to data rather than assumed:

- Recency half-life of pace (5 races), checked by predicting each race from the ones before it.
- Weight of each extra 2026 source against a Grand Prix (`python -m f1sim.validate`): sprints, practice long
  runs and test days for race pace; sprint qualifying for qualifying pace; sprints for retirement odds. A
  source whose best weight is 0 stays on file and adds nothing to that estimate.
- 2026 lap time at Yas: 2025 race pace times the median 2026/2025 ratio at the last 8 shared dry circuits.
- Strategy preferences: fitted so the 2025 tyre model reproduces the 2025 Yas strategy mix.
- Overtaking difficulty: fitted to on-track position swaps per green lap.
- Safety car, VSC and red-flag rates: 2026 season rates pulled toward Yas Marina's 2023-25 record.

## What it cannot know

The grid is simulated until qualifying is run; once a session is in OpenF1, a re-run folds it in.
Grid penalties, tyre allocations, late driver changes, team orders and weather (assumed dry) are not
modeled, the raw car telemetry and position streams are not read (the lap, sector and stint timing is), and the Soft tyre is left out because it was barely raced here in 2025. Treat the output as a
spread of plausible races, not a forecast of one result.
