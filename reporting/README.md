# Rebuild the offline report

Open [reports/index.html](../reports/index.html) in a desktop browser on an authorized computer. Select one of the five human skin or five mouse melanoma findings. Each tab presents the observation, a figure, the strength of evidence and its biological implications. Expand methods and tables for supporting counts and checks. Overview and Sources are shared across tabs.

Use the arrow buttons to step through findings. With a tab focused, arrow keys move between tabs and Home or End jumps to an endpoint. Copy the URL to retain the finding. Links such as [Steele fields](../reports/index.html#st-fields), [clinical eligibility](../reports/index.html#steele-limits) and [mouse maps](../reports/index.html#mouse-maps) open the corresponding tab and detail.

## Reproduce the mouse patch comparison

[Small wall profiles](../reports/index.html#mouse) uses the 32 one-to-one tumor patch pairs from the [archived UCI report](../reports/yummer.html#ym-evidence), ArborST revision `7359126`. These are the `pairing` rows for scenario `rna` in the [tumor contrasts](../results/yummer_archive/tumor/contrasts.tsv). The original [assignment code](../yummer/tumor/pairs.py) applies [six limits](../yummer/tumor/checks.json) to [200 µm fields](../yummer/tumor/spatial.py). Pairs are numbered in the original ledger order starting at 1. The initial pair minimizes matching cost among the selected pairs. Selecting a point on the plot loads both patches and the corresponding wall subset. **Why these two patches matched** shows each feature value, the gap and its share of the allowed limit. Enable **Mark all pairs** to open a match from either tissue map. Independent browsing exits the matched view.

The generator reads the original pair order, region masks, component sizes and anchors from the pinned report. It recreates the counts and areas in each tumor patch, checks them against a digest of the private field ledger, then verifies the equally weighted means against the archived estimates. The 1–3 cell subset subtracts the ≥4 cell counts and areas from the corresponding totals within each patch. The separate 132- and 30-pair full-tissue analyses use different rules and never enter the tumor estimates.

The restricted display record `results/yummer_qc/matched.json` contains the matching values and support information without native coordinates or cell identifiers. Normal report builds use this record. In the project analysis environment with the private HPC3 ledgers restored, set `PYTHONPATH` as in the [repository guide](../README.md) and run `python -B -m reporting.matched`. This verifies the local inputs, reruns the original assignment on the 176 and 153 eligible patches and checks each pairing, cost, measurement and summary. Add `--write` to restore a missing display record. Keep the original ledgers and raw data outside Git and the preview server.

## Verify the mouse cell classifications

[Division and distance](../reports/index.html#mouse-biology) uses all eligible cells in each tumor-rich region. The [two classification rules](../reports/index.html#mu-definitions) come from the [YUMMER response plan](../yummer/response/plan.json), [cell annotation code](../yummer/response/base.py) and [division marker code](../yummer/perivascular/data.py). The generator checks the separate gene lists, total division RNA, positive percentages and cell counts against the [gene counts](../results/yummer_archive/response/yummer_gene_counts.tsv), [response estimates](../results/yummer_archive/response/effects.tsv) and [distance bands](../results/yummer_archive/perivascular/wall-distance-contrasts.tsv).

In the project analysis environment, run `python -B -m pytest -q tests/test_report_findings.py -k 'division_definitions or original_cell_calls'`. With the private matrices and maps present, the second test uses the original annotation and [independent replay](../yummer/perivascular/replay.py) to verify the tumor-like labels. It computes the nearest wall pixel for each cell center and checks the numerator and denominator in all four distance bands in each section. The offline build needs only the archived results.

## Generate and verify

Use Python 3.11 or later, the packages listed in the repository guide, and Firefox. Run from the checkout root. The HTML is self-contained. Source links use the rest of the checkout. Do not serve the entire repository.

```bash
python -B reporting/build.py
python -B reporting/build.py --check --screenshots
python -B scripts/check_preview.py --write
```

On HPC3, use the module and compatible project environment in `scripts/env.sh` and create the Slurm log folder first.

```bash
mkdir -p runs/logs
sbatch --parsable --wait visual_review/review.sbatch reporting/build.py
```

[findings.py](findings.py) defines the tab order, labels and common panel structure. [steele.py](steele.py) and [mouse.py](mouse.py) check the archived measurements and construct the two studies independently. [study.py](study.py) supplies the overview, sources and screenshot targets. When adding a finding, use a stable ID, register its chart with [charts.js](charts.js) and extend the corresponding browser probe. Keep existing bookmarks working in [tabs.js](tabs.js).

The build recalculates the study summaries and checks the figures before embedding the data, CSS, scripts and pinned Plotly.js basic 2.35.2. It verifies local source files and anchors. External references are syntax checked only. In private desktop Firefox profiles at 1024, 1280 and 1440 pixels, the probes exercise tabs, browser history, keyboard navigation, disclosures, tables, resizing, plots and tissue controls. They reject resource requests or page overflow. Capture runs use the unchanged candidate. Inspect the desktop PNGs listed in the browser receipt under `runs/cache/illustrated/browser`. Use `FIREFOX` for a custom executable or `ARBORST_BROWSER_TMP` for browser-visible private scratch space.

The canonical page changes only after successful browser verification. Compare `reports/index.html` with the SHA-256 values in `runs/illustrated/report.json`, `runs/illustrated/browser.json` and `runs/illustrated/loopback.json`. The last receipt comes from the preview check, which tests each permitted file and rejects access to unlisted paths. Use `--check` in a fresh checkout without private screenshots. A failed build can leave an older verified page in place. Archive prior receipts before changing the study. Earlier receipts cover the [matched patch report](../archive/combined/matched_patches/), the [first tabbed report](../archive/combined/finding_tabs/) and the [preceding combined edition](../archive/combined/continuous/). The browser runner is adapted from ArborST revision 43458ea.

## View the private checkout through SSH

On simons-1, from the repository root, start the restricted preview on loopback.

```bash
python3 -B reporting/serve.py --port 8765
```

On your computer, start a local tunnel and open [the report](http://127.0.0.1:8765/reports/index.html) in your browser. Stop both commands with Ctrl+C when finished.

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 xhx@simons-1.ics.uci.edu
```
