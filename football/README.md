# Football tracking data

Measure a back line (height, width, gaps between defenders) and player speeds, first from Metrica's open tracking data, then from your own video.

![Tracked players with the back line, gaps in metres and a live stats bar](img/card.jpg)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r metrica/requirements.txt -r video/requirements.txt
```

Python 3.10+. `ffmpeg` on your PATH is optional (re-encodes the annotated video to h264).

## 1. Metrica sample data (start here)

[Metrica's sample games](https://github.com/metrica-sports/sample-data): two anonymised matches, 25 Hz, every player and the ball. Downloaded on first run into `metrica/data/` (gitignored).

```bash
cd metrica
python analyse.py                                  # game 1, 15 s before the first shot
python analyse.py --game 2 --frame 52000 --seconds 20 --defending away
```

Outputs in `metrica/out/`:

- `speeds.csv`: km/h per player, 5 Hz, whole match
- `backline.csv` + `backline.png`: line height, width, mean and widest gap per frame
- `pitch_control.png`: who reaches each part of the pitch first at `--frame` ([Spearman's model](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking), as in Laurie Shaw's tutorials)

Back line = the four deepest outfield defenders within 14 m of the deepest. Line height is measured from the goal line they defend.

## 2. Your own football video

Needs a clip with a fixed or panning wide camera (broadcast or tactical angle). Run from `football/video/`; everything goes to `out/`.

```bash
cd video
python track.py clip.mp4 --start 8 --end 13 --device mps     # detect + track + split teams
python calibrate.py clip.mp4 --click --frame 200             # or --points points.json
python metrics.py --defending 1                              # metres, speeds, back line
python render.py clip.mp4                                    # out/annotated.mp4
```

- `track.py`: YOLO + ByteTrack (supervision). Teams come from shirt colour (k-means on each track's torso colour). `out/tracks.csv` is pixel boxes with a track id and team 0/1.
- `calibrate.py`: at least 4 pairs of image point ↔ pitch point (metres, 105 × 68, origin top-left corner, centre spot 52.5, 34). Click them in a window, or write a `points.json` (format in `python calibrate.py -h`). Add `--track-camera` if the camera pans or zooms: it follows the pitch with SIFT features (players masked) and carries the homography across frames. Look at `out/calibration_check.jpg`: the pitch markings must sit on the real lines.
- `metrics.py`: pixels → metres via the foot point of each box; smoothed paths, speeds, back line. `--defending` is the team id from `tracks.csv` (render once to see which colour is which).
- `render.py`: rings, dashed back line with gaps in metres, stats bar (line height, back-line width, widest gap, fastest player).

### Model weights

Nothing is committed. Either:

- **roboflow/sports** (football-specific: finds players, goalkeepers, referees): `git clone https://github.com/roboflow/sports`, `pip install -e sports gdown`, run `examples/soccer/setup.sh` (downloads the weights), then copy `football-player-detection.pt` to `video/weights/`. This is the default path `track.py` looks for.
- **Fallback**: with no weights file `track.py` downloads ultralytics' generic `yolov8m.pt` and uses its `person` class. It also picks up referees and the crowd: cut the stands with `--crop-y` and pass the goalkeeper and referee track ids to `metrics.py --exclude`.

Footage: use your own or a clip you have the rights to. The roboflow setup script also downloads a few sample clips.

## Check against something of known size

A goal is 7.32 m wide, a penalty area 40.32 m, the centre circle 9.15 m in radius. Add the two goalposts to `points.json` as a check and `calibrate.py` prints the measured width:

```json
"checks": [{"name": "goal width", "image": [[1022, 310], [1101, 305]], "expected_m": 7.32}]
```

If it is more than about 0.5 m out, recalibrate before trusting any number. Mine were 5 m off until I did. Pitch-keypoint models can fail on odd angles (a vertical phone clip did), and a homography is only exact for things on the grass: use the feet, not the heads.

## Ideas

- Does a team's line drop deeper when it is losing? Compare `line_height_m` across a match in the Metrica data.
- Find the biggest gap in a back line just before each shot.
- Sprint counts per player from `speeds.csv` (km/h above 25).
- Add the ball (roboflow's ball model) for pass and shot speeds.
