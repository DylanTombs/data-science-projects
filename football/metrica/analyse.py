"""Metrica sample data: player speeds, back-line height/width, defender gaps, pitch control.

  python analyse.py                       # defaults: game 1, around the first shot
  python analyse.py --game 2 --defending away --frame 52000 --seconds 20
Outputs go to ./out/ (pngs + csv).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Rectangle
from scipy.signal import savgol_filter

import load as M
from pitch_control import pitch_control, velocities

FPS = 25.0
L, W = M.LENGTH, M.WIDTH
CA, CB = "#35c2ff", "#ff5a5f"


def draw_pitch(ax, line="#5f7f70", bg="#0f2a1f"):
    ax.set_facecolor(bg)
    kw = dict(fill=False, ec=line, lw=1.5)
    ax.add_patch(Rectangle((0, 0), L, W, **kw))
    ax.plot([L / 2] * 2, [0, W], c=line, lw=1.5)
    ax.add_patch(Arc((L / 2, W / 2), 18.3, 18.3, **{"ec": line, "lw": 1.5}))
    for x0, s in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0 if s == 1 else x0 - 16.5, W / 2 - 20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0 if s == 1 else x0 - 5.5, W / 2 - 9.16), 5.5, 18.32, **kw))
    ax.set_xlim(-2, L + 2); ax.set_ylim(W + 2, -2); ax.set_aspect("equal"); ax.axis("off")


def goalkeeper(pos):
    """The goalkeeper is the player who stays furthest from the halfway line on average.
    Returns (player index, x of the goal line they defend)."""
    mean_x = np.nanmean(pos[..., 0], axis=0)
    gk = int(np.nanargmax(np.abs(mean_x - L / 2)))
    return gk, (0.0 if mean_x[gk] < L / 2 else L)


def speeds_kmh(pos):
    """Smoothed speed per player and frame, km/h. pos: (frames, players, 2). Gaps stay NaN."""
    out = np.full(pos.shape[:2], np.nan)
    for p in range(pos.shape[1]):
        ok = ~np.isnan(pos[:, p]).any(axis=1)
        if ok.sum() < 30:
            continue
        xy = np.full((len(pos), 2), np.nan)
        xy[ok] = savgol_filter(pos[ok, p], 25, 2, axis=0)
        v = np.linalg.norm(np.gradient(xy, 1 / FPS, axis=0), axis=1) * 3.6
        out[ok, p] = v[ok]
    return np.where(out > 36, np.nan, out)       # >36 km/h is a tracking glitch


def back_line(def_pos, gk, own_x, outfield_within=14.0, n=4):
    """Per frame: the n deepest outfield defenders within `outfield_within` m of the deepest one.
    Returns (frames, n) player indices (-1 = none), sorted across the pitch (by y)."""
    nfr, npl = def_pos.shape[:2]
    depth = np.abs(def_pos[..., 0] - own_x)       # distance from own goal line
    depth[:, gk] = np.nan
    idx = np.full((nfr, n), -1)
    for f in range(nfr):
        order = np.argsort(np.where(np.isnan(depth[f]), np.inf, depth[f]))[:n]
        order = [p for p in order if not np.isnan(depth[f, p])]
        if not order:
            continue
        order = [p for p in order if depth[f, p] - depth[f, order[0]] < outfield_within]
        order = sorted(order, key=lambda p: def_pos[f, p, 1])
        idx[f, :len(order)] = order
    return idx


def line_metrics(def_pos, idx, own_x):
    rows = []
    for f in range(len(idx)):
        ids = [i for i in idx[f] if i >= 0]
        if len(ids) < 2:
            rows.append([np.nan] * 5)
            continue
        pts = def_pos[f, ids]
        gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        rows.append([abs(pts[:, 0].mean() - own_x), pts[:, 1].max() - pts[:, 1].min(),
                     gaps.mean(), gaps.max(), len(ids)])
    return pd.DataFrame(rows, columns=["line_height_m", "width_m", "mean_gap_m", "max_gap_m", "n_defenders"])


def default_frame(d):
    ev = d["events"]
    shots = ev[ev["Type"] == "SHOT"]
    return int(shots["Start Frame"].iloc[0]) - 100 if len(shots) else int(d["frame"][len(d["frame"]) // 2])   # 4 s before the first shot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", type=int, default=1, choices=[1, 2])
    ap.add_argument("--data", default="data", help="where the sample data is downloaded to")
    ap.add_argument("--out", default="out")
    ap.add_argument("--defending", choices=["home", "away"], help="default: the team not taking the first shot")
    ap.add_argument("--frame", type=int, help="frame for the pitch-control figure (default: 4 s before the first shot)")
    ap.add_argument("--seconds", type=float, default=15, help="window (s) before --frame for the line plots")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = M.load(a.game, a.data)
    frame = a.frame if a.frame is not None else default_frame(d)
    fidx = int(np.where(d["frame"] == frame)[0][0])
    ev = d["events"]
    shooter = ev[(ev["Type"] == "SHOT") & (ev["Start Frame"] > frame)]["Team"].str.lower()   # next shot after the frame
    defending = a.defending or ("away" if len(shooter) and shooter.iloc[0] == "home" else "home")
    home_def = defending == "home"
    def_pos, att_pos = (d["home"], d["away"]) if home_def else (d["away"], d["home"])
    gk, own_x = goalkeeper(def_pos[d["period"] == d["period"][fidx]])   # which end they defend

    # 1. speeds, every player, whole match
    spd = speeds_kmh(np.concatenate([d["home"], d["away"]], axis=1))
    allnames = [f"home_{n}" for n in d["home_names"]] + [f"away_{n}" for n in d["away_names"]]
    sp = pd.DataFrame(spd, columns=allnames); sp.insert(0, "frame", d["frame"]); sp.insert(1, "t_s", d["t"])
    sp.iloc[::5].to_csv(out / "speeds.csv", index=False, float_format="%.1f")   # 5 Hz keeps the file small
    top = sp[allnames].max().sort_values(ascending=False).head(10)
    print("top speeds (km/h):\n", top.round(1).to_string())

    # 2. back line over a window
    n0 = max(0, fidx - int(a.seconds * FPS)); sl = slice(n0, fidx + 1)
    idx = back_line(def_pos[sl], gk, own_x)
    lm = line_metrics(def_pos[sl], idx, own_x)
    lm.insert(0, "t_s", d["t"][sl]); lm.insert(0, "frame", d["frame"][sl])
    lm.to_csv(out / "backline.csv", index=False, float_format="%.2f")
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for axi, col, lab in zip(ax, ["line_height_m", "width_m", "max_gap_m"],
                             ["Line height (m from own goal)", "Back-line width (m)", "Widest gap (m)"]):
        axi.plot(lm["t_s"], lm[col].rolling(5, center=True, min_periods=1).mean(), c=CA)
        axi.set_ylabel(lab, fontsize=8)
    ax[-1].set_xlabel("time (s)"); ax[0].set_title(f"{defending} back line, {a.seconds:.0f} s up to frame {frame}")
    fig.tight_layout(); fig.savefig(out / "backline.png", dpi=130); plt.close(fig)

    # 3. pitch control at the chosen frame
    A, D_ = att_pos[fidx], def_pos[fidx]
    Av, Dv = velocities(att_pos)[fidx], velocities(def_pos)[fidx]
    am, dm = ~np.isnan(A[:, 0]), ~np.isnan(D_[:, 0])
    gx, gy = np.meshgrid(np.arange(0.75, L, 1.5), np.arange(0.75, W, 1.5))
    T = np.stack([gx.ravel(), gy.ravel()], 1)
    pc = pitch_control(A[am], Av[am], D_[dm], Dv[dm], d["ball"][fidx], T).reshape(gx.shape)
    fig, axp = plt.subplots(figsize=(10, 6.6)); draw_pitch(axp)
    axp.imshow(pc, extent=(0, L, W, 0), cmap="coolwarm", vmin=0, vmax=1, alpha=0.55, zorder=0, interpolation="bilinear")
    axp.contour(gx, gy, pc, levels=[0.5], colors="white", linewidths=1)
    axp.scatter(*A[am].T, c=CB, s=90, ec="k", zorder=3); axp.scatter(*D_[dm].T, c=CA, s=90, ec="k", zorder=3)
    axp.scatter(*d["ball"][fidx], c="#ffe14d", s=60, ec="k", zorder=4)
    ids = idx[-1][idx[-1] >= 0]
    axp.plot(*D_[ids].T, "--", c="white", lw=1.5, zorder=3)   # back line
    axp.set_title(f"Pitch control, frame {frame}: red = {'away' if home_def else 'home'} (attacking) controls, "
                  f"blue = {defending} (defending); attack holds {pc.mean() * 100:.0f}% of the pitch", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "pitch_control.png", dpi=130); plt.close(fig)
    print(f"frame {frame}: line height {lm['line_height_m'].iloc[-1]:.1f} m, width {lm['width_m'].iloc[-1]:.1f} m, "
          f"widest gap {lm['max_gap_m'].iloc[-1]:.1f} m; outputs in {out}/")


if __name__ == "__main__":
    main()
