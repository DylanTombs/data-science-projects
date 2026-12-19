"""Pitch control model (Spearman 2018, as in Laurie Shaw's LaurieOnTracking), vectorised.

For each point on a grid: the probability that the attacking team gets there first, from each
player's time to intercept (reaction time, then running at vmax) and a logistic arrival model.
"""
import math

import numpy as np

PARAMS = dict(reaction=0.7, vmax=5.0, sigma=0.45, lam=4.3, ball_v=15.0, dt=0.04)


def pitch_control(att, att_v, defn, def_v, ball, targets, p=PARAMS):
    """att/defn: (n, 2) positions (m); *_v: velocities (m/s); ball: (2,); targets: (K, 2).
    Returns (K,) probability that the attacking team controls each target."""
    pos = np.vstack([att, defn])
    vel = np.vstack([att_v, def_v])
    na = len(att)
    r = pos + vel * p["reaction"]
    tti = p["reaction"] + np.linalg.norm(targets[None] - r[:, None], axis=2) / p["vmax"]
    tball = np.linalg.norm(targets - ball[None], axis=1) / p["ball_v"]
    ta, td = tti[:na].min(0), tti[na:].min(0)
    ttc = 3 * math.log(10) * (math.sqrt(3) * p["sigma"] / math.pi + 1 / p["lam"])
    out = np.full(len(targets), np.nan)
    out[(ta - np.maximum(tball, td)) >= ttc] = 0.0   # defence there clearly first
    out[(td - np.maximum(tball, ta)) >= ttc] = 1.0   # attack there clearly first
    idx = np.where(np.isnan(out))[0]
    if len(idx):
        tt = tti[:, idx]
        tmin = np.concatenate([np.repeat(ta[idx][None], na, 0), np.repeat(td[idx][None], len(defn), 0)])
        use = (tt - tmin) < ttc                       # ignore players far behind
        t0 = tball[idx]
        ppcf = np.zeros(tt.shape)
        for k in range(1, 151):
            tk = (t0 + k * p["dt"])[None]
            prob = 1 / (1 + np.exp(-math.pi / math.sqrt(3) / p["sigma"] * (tk - tt))) * use
            rem = np.clip(1 - ppcf.sum(0), 0, 1)[None]          # probability nobody has arrived yet
            ppcf += rem * prob * p["lam"] * p["dt"]
            if (1 - ppcf.sum(0)).max() < 0.01:
                break
        out[idx] = ppcf[:na].sum(0) / np.maximum(ppcf.sum(0), 1e-9)
    return out


def velocities(pos, fps=25.0, k=2):
    """Central-difference velocities (m/s) over +-k frames. pos: (frames, players, 2)."""
    v = np.full_like(pos, np.nan)
    v[k:-k] = (pos[2 * k:] - pos[:-2 * k]) / (2 * k / fps)
    return np.clip(np.nan_to_num(v), -10, 10)
