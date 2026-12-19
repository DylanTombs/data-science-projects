"""Detect and track players in a football clip (YOLO + ByteTrack), split teams by shirt colour.

  python track.py clip.mp4 --start 8 --end 13
  python track.py clip.mp4 --weights weights/football-player-detection.pt   # roboflow/sports model

Writes out/tracks.csv (pixel boxes per frame, track id, team 0/1) and out/meta.json.
No weights are committed: see README.md. Without --weights a generic ultralytics YOLOv8 model
is downloaded and its 'person' class is used (includes referees and the crowd; use --crop-y to cut the stands).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from sklearn.cluster import KMeans
from ultralytics import YOLO

from common import meta_path

KEEP_NAMES = {"player", "goalkeeper", "person"}   # class names kept (roboflow: ball, goalkeeper, player, referee)


def shirt_feature(img, box):
    """Mean Lab colour of the middle of the torso (narrow, so little grass gets in). None if the box is tiny."""
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    crop = img[y1 + int(.2 * h):y1 + int(.5 * h), x1 + int(.3 * w):x2 - int(.3 * w)]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--weights", default="weights/football-player-detection.pt",
                    help="YOLO weights; falls back to yolov8m.pt (generic) if this file does not exist")
    ap.add_argument("--out", default="out")
    ap.add_argument("--start", type=float, default=0, help="seconds")
    ap.add_argument("--end", type=float, help="seconds (default: end of clip)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--crop-y", type=int, default=0, help="ignore detections whose feet are above this pixel row (stands)")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: automatic)")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    weights = a.weights if Path(a.weights).exists() else "yolov8m.pt"
    print("weights:", weights)
    model = YOLO(weights)
    names = model.names
    keep_cls = [i for i, n in names.items() if n in KEEP_NAMES]
    if not keep_cls:
        raise SystemExit(f"no player/person class in {names}")

    info = sv.VideoInfo.from_video_path(a.video)
    f0 = int(round(a.start * info.fps))
    f1 = min(info.total_frames, int(round(a.end * info.fps))) if a.end else info.total_frames
    tracker = sv.ByteTrack(frame_rate=int(round(info.fps)), minimum_consecutive_frames=3)
    rows, feats = [], []
    for i, frame in enumerate(sv.get_video_frames_generator(a.video, start=f0, end=f1)):
        r = model(frame, imgsz=a.imgsz, conf=a.conf, classes=keep_cls, device=a.device, verbose=False)[0]
        det = tracker.update_with_detections(sv.Detections.from_ultralytics(r))
        for box, tid, cid, conf in zip(det.xyxy, det.tracker_id, det.class_id, det.confidence):
            if box[3] < a.crop_y:
                continue
            rows.append(dict(frame=f0 + i, track_id=int(tid), role=names[int(cid)], conf=round(float(conf), 3),
                             x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
            feats.append(shirt_feature(frame, box))
        if i % 25 == 0:
            print(f"frame {f0 + i}/{f1}", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("nothing detected")
    f = np.array([x if x is not None else [np.nan] * 3 for x in feats], float)
    df[["L", "a", "b"]] = f
    # one colour per track (median), then two clusters = two teams
    per_track = df.groupby("track_id")[["L", "a", "b"]].median().dropna()
    outfield = df[df.role != "goalkeeper"].track_id.unique()
    fit = per_track.loc[per_track.index.intersection(outfield)]
    km = KMeans(2, n_init=10, random_state=0).fit(fit.to_numpy())
    team = pd.Series(km.predict(per_track.to_numpy()), index=per_track.index)
    df["team"] = df.track_id.map(team).fillna(-1).astype(int)   # -1: no usable colour
    df = df.drop(columns=["L", "a", "b"])
    df.round(1).to_csv(out / "tracks.csv", index=False)
    meta_path(out).write_text(json.dumps(dict(video=str(a.video), fps=info.fps, start_frame=f0, end_frame=f1,
                                              width=info.width, height=info.height)))
    n = df.track_id.nunique()
    print(f"{len(df)} boxes, {n} tracks (team 0: {(team == 0).sum()}, team 1: {(team == 1).sum()}) -> {out}/tracks.csv")


if __name__ == "__main__":
    main()
