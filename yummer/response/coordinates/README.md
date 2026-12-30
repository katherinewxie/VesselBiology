# RNA at native Xenium positions

This is a technical and spatial cross-check of the [two-section response analysis](../plan.json). It uses the frozen [tumor region definitions](../../tumor/plan.json). The [coordinate plan](plan.json) and later [artifact audit](artifacts/plan.json) distinguish the initial marker comparisons from follow-up screens. All analyses are exploratory. They reuse the same two sections, one per response label. Retain the original data, outputs, audit receipts, images and spatial material on authorized storage.

## Reproduction

Run from the checkout root on HPC3 with the original mouse environment, region masks, intake records, full matrices and earlier verified analyses in place. The [mouse workflow](../../README.md) and [tumor workflow](../../tumor/README.md) describe those inputs. Set `YUMMER_ROOT` to the approved run directory containing the workbook and both original region folders. The wrapper loads Miniconda via `scripts/env.sh`. Use fresh output directories or preserve the previous verified release before an intentional rebuild. The examples use XHX_LAB CPU array jobs in sample order, sensitive first.

```bash
set -eo pipefail
umask 077
test -d "$YUMMER_ROOT"
export YUMMER_ROOT
log=runs/cache/yummer/response/coordinates
mkdir -p "$log/artifacts" results/yummer/response/coordinates/artifacts
submit_coordinates() {
    sbatch --parsable --wait --account=XHX_LAB --job-name=yrna \
        --output="$log/%x-%A_%a.log" "$@"
}
submit_coordinates --array=0-1 --mem=16G yummer/run.sbatch yummer.response.coordinates.extract
submit_coordinates --array=0-1 yummer/run.sbatch yummer.response.coordinates.aggregate
submit_coordinates --array=0-1 yummer/run.sbatch yummer.response.coordinates.coverage
submit_coordinates --array=0-1 yummer/run.sbatch yummer.response.coordinates.spots
submit_coordinates yummer/run.sbatch yummer.response.coordinates.verify
submit_coordinates --array=0-1 --mem=16G yummer/run.sbatch yummer.response.coordinates.artifacts.scan
submit_coordinates yummer/run.sbatch yummer.response.coordinates.artifacts.verify
submit_coordinates yummer/run.sbatch pytest -q -p no:cacheprovider yummer/response/coordinates
```

After the complete response analysis, follow the [reporting guide](../../../reporting/README.md) for the HTML generation, Firefox checks, and local access. Each verification receipt binds the preceding inputs. A regenerated upstream verification record changes its hash and requires downstream re-verification.

## Measurement

1. [Extract molecules](extract.py) reads each original transcript file once and hashes the exact bytes passed to Arrow. The main count includes all genic calls at quality ≥20, including molecules that lack an assigned cell. A molecule enters the analysis at its own x and y, in µm, rounded down on the locked 1 µm tissue raster. Its 25 µm square selects the region. This avoids relying on the assigned cell or its centroid for this RNA measurement. The pre-existing tissue and tumor masks still depend on cell coordinates, segmentation and RNA.
2. The extraction checks whole-slide-region assigned totals for every gene against the cell matrix. It verifies actual supported area, all genic calls and 28 common genes against the previous ledger for all 25 masks. In the main mask, it also counts each of 5,006 genes separately by direct 1 µm lookup and by summing 25 µm bins. This is repeated for all Q20, assigned Q20, Q30 including unassigned, and Q20 overlapping a nucleus. The last set is a localization sensitivity, as the vendor nuclear flag depends on segmentation.
3. [Aggregate](aggregate.py) retains the numerators and two rates. With marker count m, eligible genic count N and supported area A in µm², the rates are 10,000 m/N and 1,000,000 m/A. Each quality or assignment subset uses its own N. Module rates sum the genes listed in the plan. Programs may overlap, and the same transcript can contribute to multiple reported comparisons. Keep the two denominators separate when a direction differs. A section with fewer measured transcripts per unit area can show a higher relative share even if absolute RNA density is lower.
4. The location diagnostic leaves out one 400, 800 or 1,200 µm block in either or both sections. The range includes the full section and four grid origins at every width. For positive sensitive denominators the minimum ratio is the lowest resistant rate divided by the highest sensitive rate and the maximum is the highest resistant rate divided by the lowest sensitive rate. It measures sensitivity to an influential location in these sections. It cannot capture variability between mice.

## Detection geography

[Coverage](coverage.py) uses nonoverlapping 25, 50 and 100 µm squares and weights them by the actual supported area. A group is detected when at least two of its member genes appear. A single-gene row requires one molecule. Shifting the two larger grids by half a square in each axis tests the chosen origin.

* **Observed** gives the fraction of all supported tumor area in detected squares.
* **Global depth match** gives the expected fraction after independent retention of molecules. Each sample keeps the lower of the two regional genic densities divided by its own density. All supported area stays in the denominator. This cannot correct spatially or gene-specific detection differences.
* **Local depth match** uses a draw of 2 molecules per nominal µm², hence 1,250, 5,000 and 20,000 genic molecules, respectively. Include only squares with ≥80% supported area and sufficient molecules. The reported percentage is conditional on eligible area, whose size is recorded.

For a square with N genic molecules and c marked ones, the probability of missing all c after global thinning with retention p is M(c) = (1 − p)ᶜ. After an equal-sized draw of d molecules without replacement, M(c) = choose(N − c, d) / choose(N, d), with zero when N − c < d. For G distinct symbols with counts cⱼ and total C, the probability of detecting at least two symbols is 1 − Σⱼ M(C − cⱼ) + (G − 1) M(C). These expected values use exact sampling probabilities, avoiding Monte Carlo error. Single-gene detection has probability 1 − M(C).

## Matched local RNA

[Local matching](spots.py) uses the eligible 50 µm squares above. T-marker-rich squares carry ≥3 molecules from ≥2 T-core genes. Eligible controls carry zero T-core molecules. The labels describe observed RNA in a square. A zero does not establish absence of a T cell. The method matches within a section and a 400 µm block, using square centers, maximum distance 200 µm, genic density ratio ≤1.35 and absolute difference in the 12-gene region program ≤40 per 10,000. It maximizes pair count without replacement, then minimizes the sum of squared differences scaled by these limits, with density on a log scale. A separate bipartite matching verifies maximum cardinality. No two sections are spatially registered to each other.

The primary comparison reports pooled rates in each arm. The paired difference gives each pair equal weight and has a separate leave-one-block range. The effective number of blocks is 1 / Σᵦ wᵦ², where wᵦ is the share of pairs in block b. Neither pairs nor blocks replicate animals. The design variants include different square widths and grid origins, CD3 alone and additional matching on myeloid RNA. Local co-occurrence cannot distinguish expression in adjacent cells, expression in the same cell, or a shared tissue environment.

## Acquisition checks

The [codeword scan](artifacts/scan.py) reopens the unchanged parquet file, reconstructs the codebook from the panel and cell matrix, and verifies feature, category and codeword on every Q20 call in the selected territory. It rechecks gene counts independently at Q20 and Q30. The [technical summary](artifacts/verify.py) reports every selected codeword and both native and within-field depth strata.

* A substantial field contributes ≥1% of regional genic RNA. Field rates use the genic denominator because overlapping footprints can have unequal support. Leaving out one field in either or both samples tests how much one acquisition field affects the result.
* Absolute z bins span 3 µm starting at multiples of 3. Compare bins covering ≥1% of molecules in both sections. Within-field z ranks use midpoint cumulative genic mass in 0.05 µm bins and five groups. Standardized rates use common weights proportional to the harmonic mean of genic counts in each shared depth stratum. Native z need not correspond to the same anatomical depth in two cuts.
* The [10x control definitions](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/algorithms-overview/xoa-algorithms) distinguish nonspecific detection, decoding and genomic signal. The audit includes the zero-count codes for each class. Igf2bp1 has two panel codewords. To provide an empirical scale, sum every unordered pair of different codewords in each control class separately. The combinations overlap. Their distribution describes observed variation without implying a target-specific false-positive rate, statistical significance or a correction to subtract. Gene-specific cross-reactivity and biological confounding remain possible.

## Files and checks

Under `results/yummer/response/coordinates/` the sensitive and resistant folders each contain `genes.tsv` for the full panel, `quality.tsv` for exposure, `totals.tsv` for marker counts and rates, `omissions.tsv` for spatial ranges, `coverage.tsv` for detection, and `support.tsv` and `spots.tsv` for matching. In `summary.json`, arrays follow sensitive then resistant order. Fields named `technical`, `region` and `omit800` use ratios of per-10,000 rates. Their `_area` variants use per-mm² rates. `occ`, `equal` and `draw` are observed, globally matched and locally matched percentages. The suffix is square width in µm. `spots` stores the primary match, `balanced_spots` the myeloid-adjusted version and `CD3_spots` the CD3 rule. `spot_variants` spans all supported designs. The `artifacts/` folder contains the separate technical summary, verification, codeword, field and depth tables.

The [audit](audit.py) replays marker totals, uses independent grid aggregation, checks occupancy by a recurrence and beta-function identity, and verifies all matched pairs, omission ranges and support. Each `verification.json` records file, input and code hashes and the status of the audit. Read these receipts before interpreting outputs after an interrupted run. The private fov names, full two-dimensional RNA bins, support arrays and match indices remain on the authorized filesystem. The offline report needs aggregate findings only.
