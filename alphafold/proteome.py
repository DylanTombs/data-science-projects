"""Mean pLDDT and disorder per protein across whole proteomes from the AlphaFold Database.

Usage:
  python proteome.py METJA HELPY            # per-organism archives, streamed (not stored)
  python proteome.py ECOLI --limit 500      # first 500 proteins only, stops downloading early
  python proteome.py --ids P42212 P69905    # your own list of UniProt accessions (API, one by one)

Organism = the 5-letter UniProt code in the archive name (METJA, HELPY, ECOLI, YEAST, HUMAN ...);
list them with --list. Disordered = residues with pLDDT < 50.
"""
import argparse
import csv
import gzip
import io
import re
import time
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import urllib3

FTP = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
API = "https://alphafold.ebi.ac.uk/api/prediction/{}"


def archives():
    """{CODE: (filename, size)} from the download directory listing."""
    html = requests.get(FTP, timeout=60).text
    rows = re.findall(r'<a href="(UP\d+_\d+_([A-Z0-9]+)_v\d+\.tar)">.*?align="right">([\d.]+[KMGT]?)\s*</td>', html)
    return {code: (name, size) for name, code, size in rows}


def ca_plddt(pdb_text):
    """pLDDT is stored in the B-factor column; read it from the CA atoms."""
    return np.array([float(l[60:66]) for l in pdb_text.splitlines() if l.startswith("ATOM") and l[12:16] == " CA "])


def row(acc, pl):
    return dict(accession=acc, length=len(pl), mean_plddt=round(float(pl.mean()), 2),
                frac_disordered=round(float((pl < 50).mean()), 4))


class ResumableStream(io.RawIOBase):
    """HTTP body as a file object that resumes with a Range request if the connection drops."""

    def __init__(self, url):
        self.url, self.pos, self.resp = url, 0, None

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(8):
            try:
                if self.resp is None:
                    h = {"Range": f"bytes={self.pos}-"} if self.pos else {}
                    self.resp = requests.get(self.url, headers=h, stream=True, timeout=60)
                    self.resp.raise_for_status()
                data = self.resp.raw.read(len(b))
                b[:len(data)] = data
                self.pos += len(data)
                return len(data)
            except (requests.RequestException, OSError, urllib3.exceptions.HTTPError):
                self.resp = None
                time.sleep(2)
        raise RuntimeError("download kept failing")

    def close(self):
        if self.resp is not None:
            self.resp.close()
        super().close()


def stream_archive(url, limit):
    """Read the tar while downloading it (nothing is stored); --limit stops the download early."""
    rows = []
    stream = ResumableStream(url)
    with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|") as tar:
        for m in tar:
            if not m.name.endswith(".pdb.gz"):
                continue
            pl = ca_plddt(gzip.decompress(tar.extractfile(m).read()).decode())
            rows.append(row(m.name.split("-")[1], pl))
            if len(rows) % 500 == 0:
                print(f"  {len(rows)} proteins ...", flush=True)
            if limit and len(rows) >= limit:
                break
    stream.close()
    return rows


def from_ids(ids):
    rows = []
    for acc in ids:
        r = requests.get(API.format(acc), timeout=60)
        if r.status_code != 200:
            print(f"  {acc}: not in the AlphaFold DB, skipped")
            continue
        pdb = requests.get(r.json()[0]["pdbUrl"], timeout=60).text
        rows.append(row(acc, ca_plddt(pdb)))
    return rows


def figure(results, path):
    names = list(results)
    cols = plt.cm.tab10(np.arange(len(names)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for n, c in zip(names, cols):
        m = [r["mean_plddt"] for r in results[n]]
        a.hist(m, bins=np.linspace(20, 100, 41), histtype="stepfilled", alpha=0.45, color=c, density=True,
               label=f"{n} (n={len(m)})")
    a.axvline(70, color="#888", lw=0.8, ls="--")
    a.set_xlabel("mean pLDDT per protein")
    a.set_ylabel("density")
    a.set_title("How confident is AlphaFold?")
    a.legend(frameon=False)
    data = [[100 * r["frac_disordered"] for r in results[n]] for n in names]
    bp = b.boxplot(data, tick_labels=names, patch_artist=True, showfliers=False, medianprops=dict(color="k"))
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c)
        p.set_alpha(0.6)
    for i, d in enumerate(data, 1):
        tot = 100 * sum(r["frac_disordered"] * r["length"] for r in results[names[i - 1]]) / sum(
            r["length"] for r in results[names[i - 1]])
        b.plot(i, tot, "D", color="k", ms=5)
    b.set_ylabel("% of residues with pLDDT < 50 (per protein)")
    b.set_title("Disorder per protein (◆ = whole-proteome %)")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("organisms", nargs="*", help="UniProt organism codes, e.g. METJA ECOLI HUMAN")
    ap.add_argument("--ids", nargs="+", help="UniProt accessions instead of whole organisms")
    ap.add_argument("--limit", type=int, help="stop after this many proteins per organism")
    ap.add_argument("--list", action="store_true", help="list available organism archives and sizes")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    avail = archives()
    if a.list:
        for code, (name, size) in sorted(avail.items()):
            print(f"{code:8} {size:>6}  {name}")
        return
    results = {}
    if a.ids:
        results["your list"] = from_ids([i.upper() for i in a.ids])
    for code in (c.upper() for c in a.organisms):
        if code not in avail:
            raise SystemExit(f"unknown organism {code}; try --list")
        name, size = avail[code]
        print(f"{code}: streaming {name} ({size} archive{', first %d proteins' % a.limit if a.limit else ''})")
        results[code] = stream_archive(FTP + name, a.limit)
    if not results:
        ap.error("give organism codes or --ids")
    print(f"\n{'':10}{'proteins':>9}{'mean pLDDT':>12}{'<50 residues':>14}{'% with mean<70':>16}")
    for n, rows in results.items():
        if not rows:
            continue
        L = sum(r["length"] for r in rows)
        dis = 100 * sum(r["frac_disordered"] * r["length"] for r in rows) / L
        low = 100 * np.mean([r["mean_plddt"] < 70 for r in rows])
        mp = np.average([r["mean_plddt"] for r in rows], weights=[r["length"] for r in rows])
        print(f"{n:10}{len(rows):9}{mp:12.1f}{dis:13.1f}%{low:15.1f}%")
        with open(out / f"{n.replace(' ', '_')}_proteins.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    results = {n: r for n, r in results.items() if r}
    figure(results, out / "proteomes.png")
    print(f"\nsaved {out}/proteomes.png and one CSV per organism in {out}/")


if __name__ == "__main__":
    main()
