"""What is each community? Read the declared language of recent public posts for a small sample of
accounts per community, via the public AppView (no login), and keep only the shares per community.

Writes data/languages.json: size, accounts sampled, language shares. No handles, no text.
Read-only; one request at a time with a pause between them.
"""
import argparse, collections, json, os, time, urllib.parse, urllib.request
import numpy as np

API = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"


def post_langs(did, limit):
    q = urllib.parse.urlencode({"actor": did, "limit": limit, "filter": "posts_no_replies"})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "bsky-communities/1.0"})
    feed = json.load(urllib.request.urlopen(req, timeout=15)).get("feed", [])
    # first declared language of each of the account's own posts (reposts skipped)
    return [p["post"]["record"]["langs"][0] for p in feed
            if p["post"]["author"]["did"] == did and p["post"]["record"].get("langs")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--accounts", type=int, default=14, help="accounts sampled per community (default 14)")
    ap.add_argument("--posts", type=int, default=15, help="recent posts read per account (default 15)")
    ap.add_argument("--min-size", type=int, default=20, help="skip communities smaller than this")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests (default 0.5)")
    a = ap.parse_args()

    g = np.load(os.path.join(a.data, "graph.npz"))
    ids, memb, deg = g["ids"], g["memb"], g["deg"]
    out = {}
    for c in range(int(memb.max()) + 1):
        nodes = [i for i in np.argsort(-deg) if memb[i] == c]     # busiest accounts first: they have posts to read
        if len(nodes) < a.min_size:
            continue
        shares, done = collections.Counter(), 0
        for i in nodes[:a.accounts * 3]:
            if done >= a.accounts:
                break
            try:
                langs = post_langs(str(ids[i]), a.posts)
            except Exception:
                langs = []
            time.sleep(a.delay)
            if langs:                                            # each account counts once, however much it posts
                done += 1
                for k, v in collections.Counter(langs).items():
                    shares[k] += v / len(langs)
        tot = sum(shares.values()) or 1
        out[str(c)] = {"size": len(nodes), "accounts_sampled": done,
                       "langs": {k: round(v / tot, 2) for k, v in shares.most_common(3)}}
        print(c, out[str(c)], flush=True)
    json.dump(out, open(os.path.join(a.data, "languages.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
