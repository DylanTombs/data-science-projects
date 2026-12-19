"""Interaction graph -> k-core -> Leiden communities -> 2D layout.

Reads data/edges.tsv.gz, prints sizes and modularity, saves data/graph.npz
(account ids stay inside data/, never printed).
"""
import argparse, collections, gzip, os
import igraph as ig, leidenalg, numpy as np
from scipy.sparse import coo_matrix

WEIGHT = {"like": 1, "repost": 2, "reply": 2, "follow": 1}   # a reply or repost says more than a like


def load(path):
    pair, first, raw = collections.Counter(), {}, collections.Counter()
    for i, line in enumerate(gzip.open(path, "rt")):
        s, d, kind = line.rstrip("\n").split("\t")
        raw[kind] += 1
        for x in (s, d):
            first.setdefault(x, i)
        pair[(s, d) if s < d else (d, s)] += WEIGHT[kind]
    return pair, first, raw


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("-k", type=int, default=6, help="k-core: keep accounts with at least k distinct partners (lower it for a short run)")
    ap.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution: higher = more, smaller communities")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layout-iters", type=int, default=600)
    a = ap.parse_args()

    pair, first, raw = load(os.path.join(a.data, "edges.tsv.gz"))
    print("interactions", dict(raw), "| unique pairs", len(pair))
    ids = sorted(first)
    ix = {n: i for i, n in enumerate(ids)}
    g = ig.Graph(n=len(ids), edges=[(ix[x], ix[y]) for x, y in pair])
    g.es["w"] = list(pair.values())

    core = [i for i, c in enumerate(g.coreness()) if c >= a.k]
    g = g.induced_subgraph(core)
    ids = [ids[i] for i in core]
    giant = max(g.connected_components(), key=len)
    g = g.induced_subgraph(giant)
    ids = [ids[i] for i in giant]
    print(f"k={a.k} core, giant component: {g.vcount()} accounts, {g.ecount()} links")
    if g.vcount() < 50:
        raise SystemExit("graph too small: collect for longer or lower -k")

    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="w",
                                    resolution_parameter=a.resolution, seed=a.seed)
    sizes = collections.Counter(part.membership)
    remap = {c: i for i, (c, _) in enumerate(sizes.most_common())}        # 0 = biggest
    memb = np.array([remap[c] for c in part.membership])
    print(f"{len(sizes)} communities, modularity {part.modularity:.3f}")
    print("sizes:", sorted(sizes.values(), reverse=True))

    # layout (ForceAtlas2), purely for the picture
    from fa2_modified import ForceAtlas2
    n = g.vcount()
    e = np.array(g.get_edgelist()); w = np.log1p(np.array(g.es["w"], float))
    adj = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    pos = np.random.default_rng(3).uniform(-60, 60, (n, 2))
    fa = ForceAtlas2(outboundAttractionDistribution=True, barnesHutOptimize=True, barnesHutTheta=1.2,
                     scalingRatio=2.0, gravity=1.0, verbose=False)
    pos = np.array(fa.forceatlas2(adj, pos=pos, iterations=a.layout_iters))

    np.savez(os.path.join(a.data, "graph.npz"), ids=np.array(ids), memb=memb, edges=e, ew=np.array(g.es["w"]),
             deg=np.array(g.degree()), pos=pos, first_seen=np.array([first[x] for x in ids]))
    print("saved", os.path.join(a.data, "graph.npz"))


if __name__ == "__main__":
    main()
