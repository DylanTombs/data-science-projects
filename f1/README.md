# F1 lap comparison with FastF1

Pick any race or session since 2018 and compare two drivers over one lap: speed traces, where the gap opens, and a speed-coloured track map.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Needs Python 3.9+. The first run downloads the session (about a minute) and caches it in `data/`; later runs are fast.

## Run

```bash
python compare.py 2021 "Abu Dhabi" R VER HAM                # fastest lap of each driver
python compare.py 2021 "Abu Dhabi" R VER HAM --lap 58       # the same lap number for both
python compare.py 2022 Silverstone Q VER LEC                # qualifying
```

Arguments: year, event (name or round number), session (`R`, `Q`, `S`, `FP1`...), two driver codes. Output goes to `out/`.

Sessions from 2018 to 2022 loaded without an account when I tested. Later seasons failed with "No F1 account credentials": set `F1_USERNAME` and `F1_PASSWORD` (your own F1 account) and check the [FastF1 docs](https://docs.fastf1.dev/) for the current rules.

## What you get

- `*_traces.png`: both drivers' speed over the same distance axis, with a gap panel underneath. When the line rises, the second driver is losing time to the first.
- `*_map.png`: the track coloured by speed.
- A short summary in the terminal: lap times, tyres, top speeds and the 500 m stretch where each driver gains most.

![VER vs HAM, Abu Dhabi 2021: speed traces and gap](img/traces.jpg)

Abu Dhabi 2021, fastest laps: VER 1:26.103, HAM 1:26.615. Verstappen's gap grows mainly in the final sector.

## Take it further

- Tyre age against lap time, one line per stint, to see degradation.
- The gap between two cars over a whole race, from `session.laps` (cumulative lap times).
- Add throttle, brake and gear from the same telemetry to see why a driver is quicker in a corner.
- Compare the same driver across seasons on one circuit.

## Live timing

Record a session while it runs, then load it like any other:

```bash
python -m fastf1.livetiming save race.txt
```

```python
session = fastf1.get_session(2025, "Silverstone", "R")
session.load(livedata=fastf1.livetiming.data.LiveTimingData("race.txt"))
```

Data: [FastF1](https://docs.fastf1.dev/), which uses F1's public timing feed. Not affiliated with Formula 1.
