"""Compare an AlphaFold DB prediction with an experimental PDB structure.

Usage: python compare.py P42212 1EMA [--chain A]
"""
import argparse
import difflib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

AF_API = "https://alphafold.ebi.ac.uk/api/prediction/{}"
RCSB = "https://files.rcsb.org/download/{}.pdb"
# standard AlphaFold pLDDT colours: (lower, upper, colour, label)
BANDS = [(90, 100, "#0053D6", "very high (>90)"), (70, 90, "#65CBF3", "confident (70-90)"),
         (50, 70, "#FFDB13", "low (50-70)"), (0, 50, "#FF7D45", "very low (<50)")]
AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
      "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
      "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


def fetch(url, path):
    if not path.exists():
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def read_ca(path, chain, hetatm=False):
    """{resnum: (resname, xyz, bfactor)} for CA atoms of one chain (first model only)."""
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line[:6].strip() in ("ATOM", "HETATM") and line[12:16] == " CA " and line[21] == chain:
            if line.startswith("HETATM") and line[17:20] not in AA:
                continue
            if line[16] not in " A":  # keep first altloc only
                continue
            out[int(line[22:26])] = (line[17:20], np.array([float(line[30:38]), float(line[38:46]),
                                     float(line[46:54])]), float(line[60:66]))
    return out


def match(af, ex):
    """Pair residues by number + name; fall back to sequence alignment if numbering differs."""
    ids = [i for i in af if i in ex and af[i][0] == ex[i][0]]
    if len(ids) >= 0.5 * min(len(af), len(ex)):
        return [(i, i) for i in ids]
    a_ids, e_ids = sorted(af), sorted(ex)
    a_seq = "".join(AA.get(af[i][0], "X") for i in a_ids)
    e_seq = "".join(AA.get(ex[i][0], "X") for i in e_ids)
    pairs = []
    for blk in difflib.SequenceMatcher(None, a_seq, e_seq, autojunk=False).get_matching_blocks():
        pairs += [(a_ids[blk.a + k], e_ids[blk.b + k]) for k in range(blk.size)]
    return pairs


def kabsch(P, Q):
    """Rotation R and centroids so that (P - pc) @ R.T + qc best fits Q."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T, pc, qc


def apply(X, fit):
    R, pc, qc = fit
    return (X - pc) @ R.T + qc


def core_fit(P, Q, cutoff=2.0, rounds=5):
    """Refit on residues within `cutoff` A until the set stops changing (ignores flexible loops)."""
    keep = np.ones(len(P), bool)
    for _ in range(rounds):
        fit = kabsch(P[keep], Q[keep])
        new = np.linalg.norm(apply(P, fit) - Q, axis=1) < cutoff
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
    d = np.linalg.norm(apply(P[keep], fit) - Q[keep], axis=1)
    return keep, float(np.sqrt((d ** 2).mean()))


def band_fractions(pl):
    return [(lab, float(((pl > lo) & (pl <= hi)).mean() if lo else (pl <= hi).mean()))
            for lo, hi, _, lab in BANDS]


def figure(res, plddt, dev, title, path, rmsd):
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[2, 1])
    cols = [next(c for lo, hi, c, _ in BANDS if p > lo or lo == 0) for p in plddt]
    a.bar(res, plddt, color=cols, width=1.0)
    a.set_ylim(0, 100)
    a.set_ylabel("pLDDT")
    a.set_title(title)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for *_, c, _ in BANDS],
             labels=[l for *_, l in BANDS], loc="upper center", ncol=4, fontsize=8, frameon=False,
             bbox_to_anchor=(0.5, -0.04))
    a.set_ylim(0, 100)
    b.bar(res, dev, color="#555", width=1.0)
    b.set_ylabel("CA deviation (Å)")
    b.set_xlabel("residue number (AlphaFold numbering)")
    b.axhline(rmsd, color="#c00", lw=0.8, ls="--")
    b.text(0.99, 0.95, f"RMSD {rmsd:.2f} Å (dashed)\nblank = residue not in experimental model",
           transform=b.transAxes, color="#444", va="top", ha="right", fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("uniprot", help="UniProt accession, e.g. P42212")
    ap.add_argument("pdb", help="PDB ID, e.g. 1EMA")
    ap.add_argument("--chain", default="A", help="experimental chain (default A)")
    ap.add_argument("--data", default="data", help="download folder")
    ap.add_argument("--out", default="out", help="output folder")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    data.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    uid, pid = a.uniprot.upper(), a.pdb.upper()

    meta = requests.get(AF_API.format(uid), timeout=60)
    meta.raise_for_status()
    entry = meta.json()[0]
    af_path = fetch(entry["pdbUrl"], data / Path(entry["pdbUrl"]).name)
    ex_path = fetch(RCSB.format(pid), data / f"{pid}.pdb")
    print(f"{entry['uniprotDescription']} ({entry['organismScientificName']}), {entry['entryId']} v{entry['latestVersion']}")

    af, ex = read_ca(af_path, entry.get("chainId", "A")), read_ca(ex_path, a.chain)
    if not ex:
        raise SystemExit(f"no CA atoms on chain {a.chain} of {pid}")
    pairs = match(af, ex)
    ai = np.array([p[0] for p in pairs])
    P = np.array([af[i][1] for i, _ in pairs])
    Q = np.array([ex[j][1] for _, j in pairs])
    fit = kabsch(P, Q)
    dev = np.linalg.norm(apply(P, fit) - Q, axis=1)
    rmsd = float(np.sqrt((dev ** 2).mean()))
    keep, rmsd_core = core_fit(P, Q)

    pl = np.array([v[2] for v in af.values()])
    print(f"matched CA: {len(pairs)} of {len(af)} predicted / {len(ex)} experimental residues")
    print(f"RMSD all: {rmsd:.2f} Å   core ({keep.sum()} residues within 2 Å): {rmsd_core:.2f} Å")
    print(f"mean pLDDT {pl.mean():.1f}")
    for lab, f in band_fractions(pl):
        print(f"  pLDDT {lab:<18} {100 * f:5.1f}%")
    worst = np.argsort(dev)[::-1][:3]
    print("largest deviations: " + ", ".join(f"{af[ai[k]][0]}{ai[k]} {dev[k]:.1f} Å" for k in worst))

    # aligned prediction (all atoms moved with the all-CA fit)
    lines = []
    for line in af_path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = np.array([[float(line[30:38]), float(line[38:46]), float(line[46:54])]])
            line = line[:30] + "".join(f"{v:8.3f}" for v in apply(x, fit)[0]) + line[54:]
        lines.append(line)
    pdb_out = out / f"{uid}_aligned_to_{pid}.pdb"
    pdb_out.write_text("\n".join(lines) + "\n")
    fig_out = out / f"{uid}_vs_{pid}.png"
    allres = np.array(sorted(af))
    full_dev = np.full(len(allres), np.nan)
    full_dev[np.searchsorted(allres, ai)] = dev
    figure(allres, np.array([af[i][2] for i in allres]), full_dev,
           f"{entry['uniprotDescription']}: AlphaFold {uid} vs experimental {pid}", fig_out, rmsd)
    print(f"saved {pdb_out}\nsaved {fig_out}")


if __name__ == "__main__":
    main()
