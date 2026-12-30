# Cdc42-family RNA in 15 mouse Xenium sections

Open [the 15-section atlas](../reports/cdc42_rhoj.html) for the cross-model study. The [YUMMER comparison](../reports/yummer.html#gt-compare) and [investigator report](../reports/index.html#gt-compare) share the same evidence, including 30 downloadable aggregate tables. All three HTML files work offline in a current browser with JavaScript. Keep the pages, tables, caches and screenshots in authorized storage. See [the viewing guide](../reporting/README.md#view-on-hpc3-through-ssh) for access through a private tunnel.

## What the comparison tests

We compared two cell definitions in the same sensitive and resistant YUMMER1.7 sections. The sensitive workbook entry is `yummer_tumor` and the resistant entry is `yummer_resistance`. The workbook does not identify their drug. Other sections have distinct B16, YUMM1.7, skin and LL37 labels. Only B16 has two usable controls. Counts, cells, tissue blocks, alternative labels and repeated computation provide no extra animals.

* The profile classifier uses ≥50 assigned panel transcripts and posterior ≥0.90 anywhere in the section. Neither target enters its feature matrix. Vendor seed clusters can reflect the targets indirectly.
* The earlier exclusive marker rule operates inside a frozen tumor-rich mask. We checked each barcode, centroid and the 5,006-gene vector for 75,573 sensitive and 88,647 resistant cells before intersecting the calls. Missing exposure gives a missing rate. A measured zero retains a positive denominator.
* CPM is a ratio of sums per million panel transcripts. Divide by 100 to compare with the focused report’s per-10,000 units. Among the 55,598 sensitive and 31,528 resistant cells called tumor-like by both rules, the resistant / sensitive ratio is 0.456 for *Rhoj* and 0.979 for *Cdc42*. The first difference remains within the coarse tumor states. RNA alone cannot establish activity or cause.
* *Rhoq* is absent from all 15 panel definitions. The supplied wound file is an integrated atlas of 16 public 10x libraries from five studies. It supplies no matched Parse libraries for these melanomas. We compare fibroblast and epidermal counts within each eligible library or section, preserving sampling units and showing the denominator sensitivity. Independent public melanoma comparisons remain in the [GTPase study](../yummer/gtpase/README.md).
* The 15-section study uses 250 µm occupied blocks and 1,000 spatial draws for primary gene-rate and lineage checks. The paired comparison uses 800 µm blocks and 5,000 draws. Gene counts can be sparse even in a supported cell group. State intervals condition on the parent target count. The page gives formulas and separate labels for each uncertainty calculation.
* For cells with ≥50 transcripts, `det50` averages the chance of observing ≥1 target molecule in a draw of 50 transcripts without replacement from each cell. It gives each cell equal weight. In whole-section tumor profiles, *Rhoj* detection is 22.49% in S and 10.10% in R at the measured depths. At 50 transcripts the expected fractions are 1.722% and 0.808%. For *Cdc42*, 6.36% and 5.38% become 0.419% and 0.405%. Sampling cannot recover RNA that went undetected in tissue.

## Reproduce on HPC3

Use the authorized checkout with the [verified GTPase study](../yummer/gtpase/README.md), its private caches, and the main report inputs. The project environment loads cluster Miniconda. The default spatial run is `20260916__213735__20260916_0926X-02_GaneA`. Set `XENIUM_DATA` or `YUMMER_ROOT` to override the directory. The local MSigDB v2024.1 files are discovered by [common.py](common.py) or by setting `MSIGDB_SETS` to the folder containing `mouse.sets.tsv` and `human.sets.tsv`. [The coverage record](pathway_coverage.json) pins source hashes, panel order and module membership. Human Reactome genes are matched by uppercasing the mouse symbols. Orthology has not been verified.

From the repository root, run the following to rebuild the numerical analysis, three pages and browser evidence. The [launcher](run.sh) uses `XHX_LAB` CPU jobs. It runs the matrix recount, section statistics, states and gene-set analysis in parallel after typing. It waits for all checks before rendering. Avoid concurrent writes to the same cache.

```bash
bash gtpase_skin_tumor/run.sh
```

For a separate data replay, the following commands run the analysis, recreate the archived study from local Git objects in a new private directory and check the original and corrected gene contrasts on two CPU families. The last two checks have stable records under `results/gtpase_skin_tumor/` so rebuilding HTML alone does not require the old worktree. Run them again after a relevant input or code change.

```bash
bash gtpase_skin_tumor/run.sh --analysis-only
bash gtpase_skin_tumor/run.sh --replay-original
bash gtpase_skin_tumor/run.sh --cpu-check
sbatch --parsable --wait visual_review/review.sbatch reporting/build.py
sbatch --parsable --wait visual_review/review.sbatch -m gtpase_skin_tumor.check_pages
python3 -B reporting/check_links.py
```

For development in a CPU allocation, use `source gtpase_skin_tumor/env.sh` then `python -B -m gtpase_skin_tumor.report --quick` for the atlas alone. A quick build exercises the controls but saves only the top screenshots. Rebuild all pages and run the readback before release. `python -B -m pytest -q gtpase_skin_tumor` runs the regression tests.

## Code and records

| Files | What they check or produce |
|---|---|
| [inputs.py](inputs.py), [extract.py](extract.py) | Workbook labels and physical regions, shared feature order, codewords, Q20 assignments, nuclear masks and 100 µm bins. The input receipt covers the two workbooks and nine sources per section. |
| [typing_cells.py](typing_cells.py), [common.py](common.py) | Reference profiles, held-out internal label checks, markers and cluster seeds |
| [stats.py](stats.py), [within.py](within.py) | Section tiers, cells, within-section ratios, depth, 300 matched panel genes, decomposition, detection and distances to endothelial centers |
| [robustness.py](robustness.py) | Independent MTX recount and nuclear, distance, classification and location checks |
| [states.py](states.py) | State counts, conditional intervals and complete partitions including the residual group |
| [pathways.py](pathways.py), [pathway_sets.py](pathway_sets.py) | 43 marker and signaling sets, matched draws, two screening families and their empirical tails |
| [reconcile.py](reconcile.py), [cross_checks.py](cross_checks.py) | Same-cell checks, state and rate decomposition, alternative blood-wall and cell-center distances, gene lists, disjoint-cell spatial comparisons and skin denominator analysis |
| [history.py](history.py), [portability.py](portability.py) | Archived edition and CPU checks in `history.json` and `portability.json` |
| [report.py](report.py), [shared comparison](../reporting/reconciliation.py), [central build](../reporting/build.py) | Render the verified measurements and common offline tables on all three pages |
| [browser_check.py](browser_check.py), [check_pages.py](check_pages.py) | Firefox interaction tests, source and screenshot hashes and independent readback of the installed files |

The full record is in `results/gtpase_skin_tumor/verify.json`, `runs/gtpase_skin_tumor_browser.json` and the report and browser receipts in `runs/illustrated/`. The cross-page audit writes `runs/illustrated/reconciliation.json`. Desktop and narrow screenshots are under `runs/cache/illustrated/browser/`, with the two smaller editions in `yummer/` and `cdc42_rhoj/`. See the [main guide](../reporting/README.md) for the other study checks.

## Reconciliation record

The tree at `b24e3de` supplied the original atlas. Its index and focused report were older inherited versions. The merge `1603093` selected both newer reports from `8255f1d`. The private replay from `b24e3de` reproduced the atlas HTML and 17 TSVs byte for byte on an Intel AVX-512 CPU. On the tested AMD EPYC CPU, the old selector changed 11 matched-gene sets with tied distances. Seven B16 or skin rows had different reference statistics. Stable order alone left one 0.000001 difference in reference spread. Explicit self-exclusion, stable panel order and 64-bit aggregation produced identical tables of all 52 corrected gene contrasts on both CPUs. The YUMMER comparisons agreed throughout.

The original adjustment sorted scaled probabilities and produced 333 contrast values and 805 association values above one. Recomputing Benjamini–Hochberg in raw probability order changed no archived 5% decisions on its own. The revised screen also draws distinct genes within each of 400 matched sets, excludes both targets, removes the tested transcript from within-cell exposure and computes empirical two-sided tails. It retains all 1,487 level and 1,444 between-section rows and 1,877 of 1,964 within-cell rows. The smallest adjusted empirical tails are 0.050014 and 0.062411. The two families rank associations within this panel. They cannot estimate biological replication or treatment effects.

Earlier browser checks recorded a false state-switch result at both widths because they compared row counts. The revised probe verifies the actual effect estimates and intervals for each selection. It also checks all supported module views, map colors, quality-only sections, keyboard interaction, downloads and missing-probe handling.

In the original fixed-depth calculation, subtracting log factorials introduced roundoff in groups with no molecules. The new calculation gives these cells zero probability and handles guaranteed detection separately. It uses conditional probabilities for the other cells. The analysis independently evaluates all 262 lineage and 30 section rates with integer binomial coefficients. The page check also recovers the section rates from cell-count-weighted lineage averages. This correction leaves the concentrations and tumor comparisons unchanged.
