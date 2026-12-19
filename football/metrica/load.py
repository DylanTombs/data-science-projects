"""Download and load Metrica Sports sample game 1 or 2 (CSV format), in metres.

Coordinates: pitch 105 x 68 m, x along the pitch, y across. Home always attacks towards x = 105
(second-half positions are flipped to match).
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_{g}/"
LENGTH, WIDTH = 105.0, 68.0


def download(game=1, data_dir="data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    names = [f"Sample_Game_{game}_RawTrackingData_Home_Team.csv",
             f"Sample_Game_{game}_RawTrackingData_Away_Team.csv",
             f"Sample_Game_{game}_RawEventsData.csv"]
    for n in names:
        p = data_dir / n
        if not p.exists():
            print("downloading", n)
            urllib.request.urlretrieve(BASE.format(g=game) + n, p)
    return [data_dir / n for n in names]


def _team(path):
    raw = pd.read_csv(path, header=None, skiprows=3, low_memory=False)
    ids = pd.read_csv(path, header=None, skiprows=2, nrows=1).iloc[0].tolist()
    names = [str(n) for n in ids[3:-2:2]]
    xy = raw.iloc[:, 3:].to_numpy(dtype=float)
    players = xy[:, :-2].reshape(len(raw), -1, 2)
    return raw[0].to_numpy(), raw[1].to_numpy(), raw[2].to_numpy(), players, xy[:, -2:], names


def load(game=1, data_dir="data"):
    """Returns dict: frame, period, t (s), home/away (frames, players, 2) in metres, ball (frames, 2),
    home_names/away_names, events (DataFrame). Frames are 25 Hz."""
    hp, ap, ep = download(game, data_dir)
    period, frame, t, home, hb, hn = _team(hp)
    _, _, _, away, _, an = _team(ap)
    flip = period == 2

    def to_m(a):
        a = a.copy()
        a[..., 0] *= LENGTH
        a[..., 1] *= WIDTH
        a[flip, ..., 0] = LENGTH - a[flip, ..., 0]
        a[flip, ..., 1] = WIDTH - a[flip, ..., 1]
        return a

    return dict(frame=frame, period=period, t=t, home=to_m(home), away=to_m(away), ball=to_m(hb),
                home_names=hn, away_names=an, events=pd.read_csv(ep))
