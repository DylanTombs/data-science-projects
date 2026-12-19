# AlphaFold: one protein, then a whole organism

Compare a predicted structure with the real one, then measure how confident AlphaFold is across entire proteomes.

![pLDDT per residue for GFP, with its deviation from the experimental structure underneath](img/compare.jpg)

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

**Micro: one protein.** Downloads the AlphaFold DB prediction (current version, via the API) and the experimental structure from RCSB, aligns them on CA atoms (Kabsch), and prints RMSD and pLDDT bands.

```bash
python compare.py P42212 1EMA            # GFP; add --chain B for another chain
```

GFP gives RMSD 0.34 Å over 220 residues, mean pLDDT 96.6, 93% of residues above 90. You get `out/P42212_vs_1EMA.png` (pLDDT per residue in the standard colours, per-residue deviation underneath) and `out/P42212_aligned_to_1EMA.pdb`, the prediction moved onto the experimental structure so you can load both in PyMOL or Mol*. Experimental files must exist as legacy `.pdb` (some very large entries are mmCIF only).

**Large scale: a whole organism.** Reads each per-organism archive from the [AlphaFold downloads](https://alphafold.ebi.ac.uk/download) while it downloads (nothing is stored), takes pLDDT from the B-factor column, and reports mean pLDDT and the fraction of disordered residues (pLDDT < 50) per protein.

```bash
python proteome.py --list                # organism codes and archive sizes
python proteome.py METJA HELPY           # two small proteomes, about 5 minutes
python proteome.py ECOLI --limit 500     # first 500 proteins only, stops the download early
python proteome.py --ids P42212 P69905   # your own list of UniProt accessions
```

Archive sizes: METJA 173 MB, HELPY 165 MB, ECOLI 456 MB, YEAST 1.0 GB, PLAF7 1.1 GB, HUMAN 4.8 GB. Speed depends on the EBI server (about 1,500 proteins every 2 minutes when I ran it). Results from two runs:

| | proteins | mean pLDDT | residues < 50 |
|---|---|---|---|
| *M. jannaschii* | 1,773 | 90.1 | 3.6% |
| *H. pylori* | 1,540 | 87.5 | 5.3% |

You get `out/proteomes.png` (distribution of mean pLDDT, disorder per protein) and one CSV per organism in `out/`. Each run overwrites the figure.

## Reading pLDDT and PAE for your own sequence

[AlphaFold Server](https://alphafoldserver.com/) (AlphaFold 3, Google account, daily job limit): paste a sequence from [UniProt](https://www.uniprot.org/) and run it. 

- **pLDDT** is the colour on the structure. Per residue: blue above 90 reliable, light blue 70–90 good, yellow 50–70 low, orange below 50 usually a floppy, disordered region. Download the model and it is in the B-factor column, which is what these scripts read.
- **PAE** is the plot: how sure it is about where one part sits relative to another. A dark square on the diagonal is a confident domain; dark off-diagonal blocks mean it is also confident how two domains are arranged; pale blocks mean the arrangement is a guess.

Server results are for non-commercial use only, and not for docking or drug screening.

## Ideas

- Run `compare.py` on a protein with a flexible loop or a known conformational change. Where do the deviations pile up, and is pLDDT lower there?
- Does disorder track lifestyle? Compare a bacterium, yeast and human (`proteome.py HELPY YEAST HUMAN`) and test the idea that bigger genomes have more disordered proteins.
- Find proteins with high mean pLDDT but no PDB entry, and pick one to model in a complex on AlphaFold Server.
- Do the proteins with the lowest mean pLDDT in an organism share a function? Look the accessions up in UniProt.
