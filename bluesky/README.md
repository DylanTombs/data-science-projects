# Bluesky communities

Stream live Bluesky data, find the communities in who interacts with whom, then check what they are. Mine turned out to be languages.

![The Bluesky network in 3D: language communities lifted above the English ones](img/bluesky.jpg)

12 minutes of data gave 2,946 accounts and 16 communities (modularity 0.66). Seven were almost entirely one language (German, Japanese, Spanish, French, Korean, Portuguese, Finnish); English split by topic. The algorithm never saw language.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The video needs `ffmpeg` on your path (the png does not).

## Run order

```bash
python collect.py --minutes 12     # Jetstream -> data/edges.tsv.gz
python communities.py              # graph, k-core, Leiden, layout -> data/graph.npz
python languages.py                # language shares per community -> data/languages.json
python render.py                   # output/network.png + output/network.mp4
```

- **No account needed.** `collect.py` reads the public [Jetstream](https://docs.bsky.app/docs/advanced-guides/firehose) feed and `languages.py` reads the public AppView. Nothing posts, likes, follows or logs in.
- **What counts as an edge:** one account liking, replying to or reposting another (`--follows` adds follows). Replies and reposts weigh double.
- **`communities.py -k`** is the k-core: it keeps accounts with at least k distinct partners. Default 6 suits a 12-minute run; for a short run lower it (a 3-minute run gave 275 accounts at k=6 and 2,708 at k=3). `--resolution` changes how many communities Leiden finds.
- **`languages.py`** reads the declared language (`langs`) of recent posts from 14 accounts per community and keeps only the shares. It pauses 0.5 s between requests, so 15 communities takes a few minutes.
- **`render.py`** lifts any community that is at least 75% one non-English language and labels it from `languages.json`. `--still 3.6` writes one png, `--no-video` skips the mp4.

## What you get

Per-community sizes and modularity from `communities.py`, a table of language shares from `languages.py` (aggregate only), and the spinning network: it builds in the order accounts appeared, tilts into 3D, and language communities lift off the ground with their share.

A short run, or one at a quiet hour for non-English Bluesky, may find mostly English communities. Run longer, or at a different time of day, to see more languages.

## Take it further

- Run it for a day, in hourly slices: which communities grow, which fade, when the German or Japanese ones are awake.
- Hashtags or link domains per community: read `record.facets` instead of `langs`, and see what each community talks about.
- What crosses between communities: count the edges between each pair, and look at which accounts bridge them (betweenness centrality).
- Compare edge types: does a graph of replies split differently from a graph of likes?

## Privacy

`data/` holds raw account ids and is gitignored: never commit it. Publish findings (community sizes, language shares), not individual accounts. The scripts print no handles, and `languages.json` and the render contain none.
