# Internal YUMMER result tables

[View the combined analysis](../../reports/index.html#mouse) and [inspect segmentation quality](../../reports/index.html#mouse-maps). This directory contains **135 original table downloads** extracted from the [private mouse report](../../reports/yummer.html) at ArborST revision `7359126074e5e02cf193361fc17a063c6032b03e` on the `uci` branch. Keep the reports, derivative data and screenshots on authorized storage. Do not publish or push them.

The [manifest](manifest.json) lists the original report checksum, table labels, row counts, byte counts and SHA-256 values. The archive includes whole-section, tumor-region, treatment-response, perivascular and GTPase results. Tables preserve the original report downloads byte for byte. Some exports contain selected rows or columns. The report's 30 reconciliation downloads already exist in [the cross-study results](../gtpase_skin_tumor). The archive checks and reuses those files.

## Interpretation

`yummer_tumor` is the sensitive section (S). `yummer_resistance` is the resistant section (R). There is one post-treatment section per label. The study records lack mouse identifiers, treatment details, timing and the formal response definition. The differences and spatial resampling ranges describe these two sections. Fields, cells, profiles, spatial draws and public datasets cannot provide animal-level replication for this contrast.

- [Whole sections](whole/comparison.tsv) and [tumor-rich regions](tumor/contrasts.tsv) use distinct denominators. The latter uses a common RNA boundary and includes local stroma.
- [Cell density](perivascular/cells-per-area.tsv) and [nearest-wall contrasts](perivascular/wall-distance-contrasts.tsv) include the counts behind the distance chart. Rates measure predicted wall neighborhoods in supported tissue.
- [Response comparisons](response/effects.tsv), [RNA counts](response/yummer_gene_counts.tsv) and [same-cell comparisons](../gtpase_skin_tumor/scopes.tsv) retain the separate RNA gates. Review [the original analysis plans](../../yummer/README.md) before combining measurements.

## Reproduce the archive checks

From the repository root, use Python 3.11 or later. The first command verifies all 165 tables and the manifest. The second restores missing YUMMER exports from the archived HTML after checking all existing files. It refuses to overwrite changes. Neither command executes the archived page or requires raw Xenium inputs.

```bash
python -B reporting/recover_mouse.py
python -B reporting/recover_mouse.py --write
```

The following read-only checks require the private HPC3 outputs in `results/yummer/`. The second additionally requires NumPy and `runs/cache/yummer/`. It replays the wall labels, DAPI orientation, intensity scaling and tile selection from the cached 1 µm rasters.

```bash
python -B reporting/recover_mouse.py --check-local
python -B reporting/recover_mouse.py --check-cache
```

The local geometry check covers the two archived verification records, the 93 files listed in their result ledgers, 56 script and dependency entries across the two receipts, and comparisons of 10 compressed display planes and two exported tables. Later response, neighborhood and GTPase evidence comes from the archived downloads and embedded records. A full rerun from raw inputs requires the separately controlled analysis environment and original assay data.
