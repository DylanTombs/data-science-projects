"""Annotated video: team rings, dashed back line with gaps in metres, live stats panel.

  python render.py clip.mp4
Needs out/tracks.csv, out/pitch_tracks.csv and out/metrics.csv (track.py, calibrate.py, metrics.py).
Writes out/annotated.mp4.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import load_meta

COL = {0: (255, 194, 53), 1: (95, 90, 255), -1: (200, 200, 200)}   # BGR: team 0 cyan-blue, team 1 coral
FONT = cv2.FONT_HERSHEY_DUPLEX


def pill(img, text, centre, scale, col=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
    x, y = int(centre[0] - tw / 2), int(centre[1] + th / 2)
    p = 6
    ov = img.copy()
    cv2.rectangle(ov, (x - p, y - th - p), (x + tw + p, y + p), (16, 12, 10), -1)
    cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
    cv2.putText(img, text, (x, y), FONT, scale, col, 2, cv2.LINE_AA)


def panel(img, cells):
    h, w = img.shape[:2]
    s = w / 1080
    x0, x1, y0, hh = int(20 * s), w - int(20 * s), int(24 * s), int(112 * s)
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y0 + hh), (16, 12, 10), -1)
    cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
    cw = (x1 - x0) / len(cells)
    for i, (lab, val) in enumerate(cells):
        cx = int(x0 + cw * (i + .5))
        for txt, yy, sc, col in ((lab, 36, 0.5, (236, 215, 150)), (val, 88, 0.95, (255, 255, 255))):
            (tw, _), _ = cv2.getTextSize(txt, FONT, sc * s, 2)
            cv2.putText(img, txt, (cx - tw // 2, y0 + int(yy * s)), FONT, sc * s, col, 2 if sc > .6 else 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    meta = load_meta(out)
    tr = pd.read_csv(out / "tracks.csv")
    pt = pd.read_csv(out / "pitch_tracks.csv").set_index(["frame", "track_id"])
    m = pd.read_csv(out / "metrics.csv").set_index("frame")
    tr = tr.join(pt[["x_m", "y_m", "speed_kmh", "backline"]], on=["frame", "track_id"])
    by_frame = {f: g for f, g in tr.groupby("frame")}

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta["start_frame"])
    W, H = meta["width"], meta["height"]
    raw = out / "annotated_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), meta["fps"], (W, H))
    s = W / 1080
    ema = {}
    for f in range(meta["start_frame"], meta["end_frame"]):
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(f)
        if g is not None:
            for _, r in g.iterrows():
                cx, by, w = int((r.x1 + r.x2) / 2), int(r.y2), r.x2 - r.x1
                cv2.ellipse(img, (cx, by), (int(max(14, w * .7)), int(max(5, w * .24))), 0, 0, 360, COL[int(r.team)], max(2, int(3 * s)), cv2.LINE_AA)
            bl = g[g.backline.astype(bool)].sort_values("y_m")
            line_col = COL[int(bl.team.iloc[0])] if len(bl) else COL[-1]
            pts = [((r.x1 + r.x2) / 2, r.y2, r.x_m, r.y_m) for r in bl.itertuples()]
            for p, q in zip(pts, pts[1:]):
                A, B = np.array(p[:2]), np.array(q[:2])
                L = np.linalg.norm(B - A)
                u = (B - A) / max(L, 1)
                d = 0
                while d < L:
                    cv2.line(img, tuple(int(v) for v in A + u * d), tuple(int(v) for v in A + u * min(d + 12 * s, L)), line_col, max(2, int(3 * s)), cv2.LINE_AA)
                    d += 22 * s
                gap = float(np.hypot(p[2] - q[2], p[3] - q[3]))
                key = (round(p[0] / 80), round(q[0] / 80))
                ema[key] = gap if key not in ema else 0.75 * ema[key] + 0.25 * gap
                pill(img, f"{ema[key]:.0f} m", (A + B) / 2 - [0, 46 * s], 0.7 * s, line_col)
        if f in m.index:
            row = m.loc[f]
            fk = row.fastest_kmh
            panel(img, [("LINE HEIGHT", f"{row.line_height_m:.0f} m"), ("BACK LINE WIDTH", f"{row.width_m:.0f} m"),
                        ("WIDEST GAP", f"{row.widest_gap_m:.0f} m"), ("FASTEST PLAYER", "--" if pd.isna(fk) else f"{fk:.0f} km/h")])
        vw.write(img)
    vw.release()
    final = out / "annotated.mp4"
    if shutil.which("ffmpeg"):    # re-encode to h264 so it plays everywhere
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(final)], check=True)
        raw.unlink()
    else:
        raw.rename(final)
    print("wrote", final)


if __name__ == "__main__":
    main()
