"""Pitch coordinates in metres -> speeds, back-line height and width, gaps between defenders.

  python metrics.py --defending 1            # team 1 is defending (see out/tracks.csv, or render.py colours)
  python metrics.py --defending 0 --goal-x 0 --exclude 7 12
Back line = the (up to 4) deepest outfield defenders within 14 m of the deepest one.
Line height = how far that line is from the goal line the team defends (metres).
Writes out/pitch_tracks.csv (x_m, y_m, speed per track and frame) and out/metrics.csv (per frame).
Only players the camera sees are measured: a back line half out of shot gives a wrong width.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from common import LENGTH, apply_h, load_meta

MAX_KMH = 36.0       # above this is a tracking glitch, not a player


def to_pitch(df, hom, start):
    H = hom["H"]
    foot = np.c_[(df.x1 + df.x2) / 2, df.y2].astype(float)
    idx = np.clip(df.frame.to_numpy() - start, 0, len(H) - 1)
    xy = np.empty_like(foot)
    for k in np.unique(idx):
        m = idx == k
        xy[m] = apply_h(H[k], foot[m])
    df["x_m"], df["y_m"] = xy[:, 0], xy[:, 1]
    return df


def smooth_and_speed(df, fps):
    """Per track: fill gaps up to 12 frames, smooth the path, speed in km/h from the smoothed path."""
    out = []
    for tid, g in df.groupby("track_id"):
        g = g.set_index("frame").sort_index()
        g = g.reindex(range(g.index.min(), g.index.max() + 1))
        for c in ("x_m", "y_m"):
            g[c] = g[c].interpolate(limit=12, limit_area="inside")
        g[["track_id", "team", "role"]] = g[["track_id", "team", "role"]].ffill()
        g = g.dropna(subset=["x_m"]).copy()
        g["speed_kmh"] = np.nan
        if len(g) >= 13:
            w = min(25, len(g) - (1 - len(g) % 2))
            xy = savgol_filter(g[["x_m", "y_m"]].to_numpy(), w, 2, axis=0, mode="interp")
            v = savgol_filter(g[["x_m", "y_m"]].to_numpy(), w, 2, deriv=1, delta=1 / fps, axis=0, mode="interp")
            g["x_m"], g["y_m"] = xy[:, 0], xy[:, 1]
            g["speed_kmh"] = np.linalg.norm(v, axis=1) * 3.6
            g.loc[g.speed_kmh > MAX_KMH, "speed_kmh"] = np.nan
        out.append(g.reset_index(names="frame"))
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    ap.add_argument("--defending", type=int, required=True, choices=[0, 1], help="team id of the defending side")
    ap.add_argument("--goal-x", type=float, choices=[0, LENGTH], help="x of the goal line they defend (default: from their mean position)")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="track ids to leave out of the back line (goalkeeper, referee)")
    ap.add_argument("--within", type=float, default=14.0, help="m behind the deepest defender still counted in the line")
    a = ap.parse_args()

    out = Path(a.out)
    meta = load_meta(out)
    df = pd.read_csv(out / "tracks.csv")
    hom = np.load(out / "homography.npz")
    df = to_pitch(df, hom, int(hom["start_frame"]))
    df = df[(df.x_m.between(-5, LENGTH + 5)) & (df.y_m.between(-5, 73))]       # drop crowd / off-pitch
    pt = smooth_and_speed(df, meta["fps"])

    d = pt[(pt.team == a.defending) & (pt.role != "goalkeeper") & ~pt.track_id.isin(a.exclude)]
    own_x = a.goal_x if a.goal_x is not None else (0.0 if d.x_m.mean() < LENGTH / 2 else LENGTH)
    print(f"team {a.defending} defends x = {own_x:g}")
    rows, member = [], []
    for fr, g in d.groupby("frame"):
        g = g.assign(depth=(g.x_m - own_x).abs()).sort_values("depth")
        line = g[g.depth - g.depth.iloc[0] < a.within].head(4).sort_values("y_m")
        member += [(fr, t) for t in line.track_id]
        if len(line) < 2:
            continue
        gaps = np.linalg.norm(np.diff(line[["x_m", "y_m"]].to_numpy(), axis=0), axis=1)
        rows.append(dict(frame=fr, line_height_m=abs(line.x_m.mean() - own_x), width_m=line.y_m.max() - line.y_m.min(),
                         widest_gap_m=gaps.max(), n_defenders=len(line), gaps_m=" ".join(f"{x:.1f}" for x in gaps)))
    m = pd.DataFrame(rows)
    fastest = pt.loc[pt.groupby("frame").speed_kmh.idxmax().dropna()][["frame", "track_id", "speed_kmh"]]
    m = m.merge(fastest.rename(columns={"track_id": "fastest_id", "speed_kmh": "fastest_kmh"}), on="frame", how="left")
    m.insert(1, "t_s", (m.frame - meta["start_frame"]) / meta["fps"])
    pt["backline"] = [(f, t) in set(member) for f, t in zip(pt.frame, pt.track_id)]
    pt.round(2).to_csv(out / "pitch_tracks.csv", index=False)
    m.round(2).to_csv(out / "metrics.csv", index=False)
    print(m[["line_height_m", "width_m", "widest_gap_m", "fastest_kmh"]].describe().loc[["mean", "min", "max"]].round(1))
    print(f"wrote {out}/pitch_tracks.csv and {out}/metrics.csv")


if __name__ == "__main__":
    main()
