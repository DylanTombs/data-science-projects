"""Shared bits: pitch geometry, metadata, homography helpers."""
import json
from pathlib import Path

import cv2
import numpy as np

LENGTH, WIDTH = 105.0, 68.0   # pitch in metres; x along the pitch, y across, origin = top-left corner
GOAL_WIDTH = 7.32

# Landmarks you can mark (x, y in metres) on a 105 x 68 pitch, left half. Mirror with x -> 105 - x.
LANDMARKS = {
    "corner (top-left)": (0, 0), "corner (bottom-left)": (0, 68),
    "halfway line, top touchline": (52.5, 0), "halfway line, bottom touchline": (52.5, 68),
    "centre spot": (52.5, 34), "centre circle, top": (52.5, 24.85), "centre circle, bottom": (52.5, 43.15),
    "penalty box, top-left corner": (16.5, 13.84), "penalty box, bottom-left corner": (16.5, 54.16),
    "six-yard box, top corner": (5.5, 24.84), "six-yard box, bottom corner": (5.5, 43.16),
    "goalposts (left goal)": ((0, 30.34), (0, 37.66)), "penalty spot (left)": (11, 34),
}


def meta_path(out):
    return Path(out) / "meta.json"


def load_meta(out):
    return json.loads(meta_path(out).read_text())


def apply_h(H, pts):
    """Apply a 3x3 homography to (n, 2) points."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def pitch_lines():
    """Polylines (lists of metre points) of the main pitch markings, for drawing a calibration check."""
    L, W = LENGTH, WIDTH
    lines = [[(0, 0), (L, 0), (L, W), (0, W), (0, 0)], [(L / 2, 0), (L / 2, W)]]
    for x0, s in ((0, 1), (L, -1)):
        lines.append([(x0, 13.84), (x0 + s * 16.5, 13.84), (x0 + s * 16.5, 54.16), (x0, 54.16)])
        lines.append([(x0, 24.84), (x0 + s * 5.5, 24.84), (x0 + s * 5.5, 43.16), (x0, 43.16)])
    t = np.linspace(0, 2 * np.pi, 80)
    lines.append([(L / 2 + 9.15 * np.cos(a), W / 2 + 9.15 * np.sin(a)) for a in t])
    return lines


def interp_poly(poly, n=30):
    pts = []
    for a, b in zip(poly, poly[1:]):
        pts += [(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u) for u in np.linspace(0, 1, n, endpoint=False)]
    return pts + [poly[-1]]
