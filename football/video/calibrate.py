"""Turn pixels into metres: a homography from >= 4 image <-> pitch point pairs.

Give the pairs in a JSON file ...
  python calibrate.py clip.mp4 --points points.json
... or click them (click a landmark in the frame, then type its pitch x y in metres):
  python calibrate.py clip.mp4 --click --frame 0
Moving camera: add --track-camera (follows the pitch with SIFT features, people masked using out/tracks.csv).

points.json:
  {"frame": 0,
   "points": [{"image": [812, 440], "pitch": [52.5, 34]}, ...],
   "checks": [{"name": "goal width", "image": [[1022, 310], [1101, 305]], "expected_m": 7.32}]}
Pitch coordinates: metres, 105 x 68, x along the pitch, y across, origin top-left corner
(so the centre spot is 52.5, 34). Run track.py first (it writes out/meta.json).
Writes out/homography.npz and out/calibration_check.jpg (pitch markings drawn on the frame: look at it).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import LANDMARKS, apply_h, interp_poly, load_meta, pitch_lines


def read_frame(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx}")
    return img


def click_points(img):
    """OpenCV window: click a landmark, then enter its pitch coordinates in the terminal."""
    print("Landmarks (metres):")
    for k, v in LANDMARKS.items():
        print(f"  {k}: {v}")
    print("Click a point in the window, then type 'x y' (metres) here. Empty line = skip, q = finish (need >= 4).")
    pts, click = [], {}
    win = "calibrate: click landmark (q to finish)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda e, x, y, f, p: click.update(xy=(x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        show = img.copy()
        for p in pts:
            cv2.circle(show, tuple(int(v) for v in p["image"]), 6, (0, 255, 255), -1)
        if "xy" in click:
            cv2.circle(show, click["xy"], 8, (0, 0, 255), 2)
        cv2.imshow(win, show)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if "xy" in click:
            s = input(f"pitch x y for pixel {click['xy']}: ").strip()
            if s:
                try:
                    px, py = (float(v) for v in s.replace(",", " ").split())
                    pts.append(dict(image=list(click["xy"]), pitch=[px, py]))
                except ValueError:
                    print("  need two numbers")
            click.clear()
    cv2.destroyAllWindows()
    return pts


def solve(points):
    src = np.array([p["image"] for p in points], np.float32)
    dst = np.array([p["pitch"] for p in points], np.float32)
    if len(src) < 4:
        raise SystemExit("need at least 4 point pairs")
    H, _ = cv2.findHomography(src, dst, 0 if len(src) == 4 else cv2.RANSAC, 0.8)
    err = np.linalg.norm(apply_h(H, src) - dst, axis=1)
    return H, err


def camera_chain(video, f0, f1, ref, tracks_csv):
    """Homographies frame -> reference frame for every frame in [f0, f1) using SIFT on the static scene.
    Keyframes every 5 frames are chained; other frames are matched to their nearest keyframe."""
    import pandas as pd
    boxes = {}
    if Path(tracks_csv).exists():
        for fr, g in pd.read_csv(tracks_csv).groupby("frame"):
            boxes[int(fr)] = g[["x1", "y1", "x2", "y2"]].to_numpy()
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    gray = []
    for _ in range(f0, f1):
        ok, im = cap.read()
        if not ok:
            break
        gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    n = len(gray)
    sift = cv2.SIFT_create(4000)
    feats = []
    for i, g in enumerate(gray):
        m = np.full(g.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.get(f0 + i, []):
            m[max(0, int(y1) - 15):int(y2) + 15, max(0, int(x1) - 15):int(x2) + 15] = 0   # mask players
        feats.append(sift.detectAndCompute(g, m))
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))

    def h_ij(i, j):          # pixels of frame i -> pixels of frame j
        (ki, di), (kj, dj) = feats[i], feats[j]
        if di is None or dj is None or len(ki) < 8 or len(kj) < 8:
            return np.eye(3)
        good = [m for m, n_ in flann.knnMatch(di, dj, k=2) if m.distance < 0.7 * n_.distance]
        if len(good) < 8:
            return np.eye(3)
        A = np.float32([ki[m.queryIdx].pt for m in good]); B = np.float32([kj[m.trainIdx].pt for m in good])
        H, _ = cv2.findHomography(A, B, cv2.USAC_MAGSAC, 2.0)
        return np.eye(3) if H is None else H

    r = ref - f0
    to_ref = {r: np.eye(3)}
    fwd = list(range(r, n, 5)) + [n - 1]
    back = list(range(r, -1, -5)) + ([0] if r % 5 else [])
    for seq in (fwd, back):
        for a_, b_ in zip(seq, seq[1:]):
            if b_ not in to_ref:
                to_ref[b_] = to_ref[a_] @ h_ij(b_, a_)
    for i in range(n):
        if i not in to_ref:
            k = min(to_ref, key=lambda k: abs(k - i))
            to_ref[i] = to_ref[k] @ h_ij(i, k)
    return [to_ref[i] for i in range(n)]


def draw_check(img, H, checks):
    Hi = np.linalg.inv(H)
    for poly in pitch_lines():
        q = apply_h(Hi, interp_poly(poly))
        q = q[(np.abs(q) < 20000).all(1)]
        if len(q) > 1:
            cv2.polylines(img, [np.int32(q)], False, (255, 0, 255), 3, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--points", help="JSON with image <-> pitch pairs")
    ap.add_argument("--click", action="store_true", help="click the points in an OpenCV window")
    ap.add_argument("--frame", type=int, help="video frame the points belong to (default: first tracked frame)")
    ap.add_argument("--track-camera", action="store_true", help="moving camera: carry the homography across frames")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    out = Path(a.out)
    meta = load_meta(out)
    f0, f1 = meta["start_frame"], meta["end_frame"]
    spec = json.loads(Path(a.points).read_text()) if a.points else {}
    frame = a.frame if a.frame is not None else spec.get("frame", f0)
    img = read_frame(a.video, frame)
    if a.click:
        spec["points"] = click_points(img)
        spec["frame"] = frame
        (out / "points.json").write_text(json.dumps(spec, indent=1))
        print("saved", out / "points.json")
    if not spec.get("points"):
        raise SystemExit("give --points points.json or --click")

    H, err = solve(spec["points"])
    for p, e in zip(spec["points"], err):
        print(f"  {p['image']} -> {p['pitch']}: off by {e:.2f} m")
    print(f"reprojection error: mean {err.mean():.2f} m, max {err.max():.2f} m"
          + ("  <- check the points" if err.max() > 1.0 else ""))
    for c in spec.get("checks", []):
        a_, b_ = apply_h(H, c["image"])
        got = float(np.linalg.norm(a_ - b_))
        print(f"check {c['name']}: {got:.2f} m (expected {c['expected_m']} m, off by {got - c['expected_m']:+.2f} m)")

    if a.track_camera:
        print("tracking camera motion ...")
        to_ref = camera_chain(a.video, f0, f1, frame, out / "tracks.csv")
        Hs = np.stack([H @ t for t in to_ref])
    else:
        Hs = H[None]
    np.savez(out / "homography.npz", H=Hs, start_frame=f0, ref_frame=frame)
    cv2.imwrite(str(out / "calibration_check.jpg"), draw_check(img, H, spec.get("checks", [])))
    if a.track_camera:   # also show the last frame: drift shows up there
        last = read_frame(a.video, f0 + len(Hs) - 1)
        cv2.imwrite(str(out / "calibration_check_last.jpg"), draw_check(last, Hs[-1], []))
    print("wrote", out / "homography.npz", "and", out / "calibration_check.jpg")


if __name__ == "__main__":
    main()
