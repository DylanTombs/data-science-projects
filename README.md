# 5 data science projects to do now

The code behind my reel. Each folder runs on its own, with its own README. The full guide (what makes each one a good project, the order to learn in): [dylantombs.github.io/guides/data](https://dylantombs.github.io/guides/data/).

| | Project | What it does |
|---|---|---|
| 1 | [`f1/`](f1/) | Pull any F1 session with FastF1 and compare two drivers' laps: speed traces, where the gap opens, a speed-coloured track map |
| 2 | [`bluesky/`](bluesky/) | Stream live Bluesky data, find communities in who interacts with whom, check what they are (mine were languages), render it in 3D |
| 3 | [`football/`](football/) | Back line height, width, gaps and player speeds: first from Metrica's open tracking data, then from your own video with YOLO |
| 4 | Harvard | No code: [CS50's Introduction to Programming with R](https://cs50.harvard.edu/r/), then the [HarvardX Data Science](https://www.harvardonline.harvard.edu/course/data-science-professional-certificate) modelling courses (free to audit). Then use them on the data from the other folders |
| 5 | [`alphafold/`](alphafold/) | Compare an AlphaFold prediction with the real structure, then measure confidence and disorder across whole organisms |

![The Bluesky network in 3D: language communities lifted above the English ones](bluesky/img/bluesky.jpg)

## Start

```bash
git clone https://github.com/DylanTombs/data-science-projects
cd data-science-projects/f1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python compare.py 2021 "Abu Dhabi" R VER HAM
```

Every project downloads its data on first run into its own `data/` folder (gitignored). No footage, model weights or collected social data are in this repo.

Order I'd do them in: Harvard R alongside everything, then F1, Bluesky, AlphaFold, and football last.

MIT licence.
