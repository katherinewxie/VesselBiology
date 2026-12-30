# RNA reference cross-check

The [response study](../plan.json) compares two private Xenium regions. This supplementary analysis asks whether a different way of selecting cells gives similar expression contrasts. It also asks whether myeloid RNA reflects a shift between two programs learned outside these sections. There is one section per response label. The public libraries cannot estimate drug response, and the two methods use the same tissue, counts and prior RNA-defined territories.

## Reproduction

Use an authorized checkout with the [verified tumor study](../../tumor/README.md), including its cached matrices, territory and raw GEO files. All calculations run on CPUs with the existing environment. No external upload or fresh data download is required. Preserve prior outputs before intentional regeneration. Run these commands from the project root and also rebuild the [combined HTML report](../../../reporting/README.md) after the full response analysis.

```bash
set -eo pipefail
umask 077
mkdir -p runs/cache/yummer/response/refcheck results/yummer/response/refcheck
refcheck_job() {
    sbatch --parsable --wait --output=runs/cache/yummer/response/refcheck/%x-%A_%a.log "$@"
}
refcheck_job --job-name=ym-refoff --array=0-5%4 yummer/run.sbatch yummer.response.refcheck.sources
refcheck_job --job-name=ym-reffit yummer/run.sbatch yummer.response.refcheck.fit
refcheck_job --job-name=ym-refapply --array=0-1 yummer/run.sbatch yummer.response.refcheck.transfer
refcheck_job --job-name=ym-refverify yummer/run.sbatch yummer.response.refcheck.verify
refcheck_job --job-name=ym-reftypes --array=0-5%4 yummer/run.sbatch yummer.response.refcheck.offmarkers
refcheck_job --job-name=ym-refstates yummer/run.sbatch yummer.response.refcheck.myeloid
refcheck_job --job-name=ym-refaudit yummer/run.sbatch yummer.response.refcheck.audit
refcheck_job --job-name=ym-reftest yummer/run.sbatch pytest -q -p no:cacheprovider yummer/response/refcheck
```

## What transfers across assays

1. [The plan](plan.json) describes this exploratory analysis. [sources.py](sources.py) checks the files in the previous release and compares every shared single-cell count with the raw public matrices. It retrieves T receptor RNA and myeloid markers absent from Xenium. [GSE208205](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208205) comprises six whole YUMMER1.7 tumor preparations from exercised or sedentary mice. See [the source study](https://aacrjournals.org/cancerimmunolres/article/11/9/1168/728484/Aerobic-Exercise-Alters-the-Melanoma) for their design. These data and [GSE129218 skin](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE129218) also informed the previously frozen region analysis.
2. [fit.py](fit.py) labels cells within each reference library using RNA proxies. Public myeloid labels use Lyz2, Tyrobp, C1qa, C1qb, C1qc, Fcer1g and Lst1. Public T labels use Trac, Trbc1 and Trbc2. Tumor proxies rely on a neural-enriched program with low immune and matrix evidence, including some genes from the alternate 35-gene program. These proxies are uncertain. The competing NK proxy has poor held-out recovery. No prior cluster labels train the model. The matrix-rich reference cluster 18 is retained as a diagnostic because its origin is ambiguous.
3. The transferable feature universe excludes all genes in the main response gates, modules and individual outcomes, the 12 and 35 territory genes, the anchors and selected technical families. Each public tumor contributes one pooled rate per class per gene. These rates use eligible molecules only. The marker ranking compares the class 20th percentile to the highest 80th percentile among competing classes or either five-week normal skin pool. Select at most 24 supported genes per class. Fit separately in each leave-one-library-out fold and then on all six libraries. Check agreement with the public proxies where defined, retaining abstentions in the denominator. Separately evaluate nine-week skin. The extra guard was designed after inspecting public results, including fold behavior and ambiguous calls. Its fold diagnostics are descriptive.
4. [transfer.py](transfer.py) uses the resulting gene sets to classify each Xenium segment without the response label. A positive gene contributes at most two counts. A call needs three counts, two distinct genes and at least twice the competing count. The guard requires additional lineage evidence and screens candidate tumor calls for vascular and stromal RNA. The exclusive primary response gates never enter this selection. Their overlap with transfer is evaluated afterward. All cells enter the appropriate regional denominators, including unresolved and mixed cells.
5. [verify.py](verify.py) checks the previous cell-wise mask export, re-pools all 5,006 genes in each mapped group, checks module counts and totals, and records source and result hashes. Expression rates here always use original assigned marker counts per 10,000 assigned genic molecules. The common-depth sensitivity retains cells with at least 200 eligible molecules. It draws 200 of those molecules without replacement for reassignment only. It repeats the draw eight times, reporting the range of ratios and the unthinned eligible subset. Neither these ranges nor the six reference omissions estimate between-mouse uncertainty.

The private directory `results/yummer/response/refcheck` contains `summary.json`, `verification.json`, reference marker lists, the fold and cluster ledgers, full count and gate-overlap tables, and a post hoc `concordance.tsv`. In this last table, `confirmed` means any same-gate evidence, including mixed cells. It indicates agreement between RNA criteria. `single` requires a single passing gate, `mixed` retains additional gates and `without_gate` excludes the matching gate. In the JSON, divide each marker numerator by `library` and multiply by 10,000. Divide `n` by area in square millimetres to obtain mapped density. The abundance estimates depend strongly on marker retention and should not be taken as complete cell censuses.

## Myeloid state challenge

The [post hoc plan](myeloid_plan.json) follows the observed Ccr2 and Mmp12 contrasts. [offmarkers.py](offmarkers.py) extracts Ly6c2, Plac8, Retnlg and C1qa/b/c from the public matrices only. [myeloid.py](myeloid.py) defines two extreme RNA groups among reference myeloid cells. It compares a Ly6c2/Plac8-rich group (L) to a C1q-rich group (Q). Related expression programs occur in [murine melanoma](https://pmc.ncbi.nlm.nih.gov/articles/PMC10478295/) and [mouse and human tumors](https://pmc.ncbi.nlm.nih.gov/articles/PMC8982148/). These studies motivate marker choice. Neither program identifies tissue origin, arrival time or fate.

The fit excludes the original response features, broad transfer markers and extra guard genes. Each reference fold selects up to ten genes per program. A cell is ranked by the difference in program counts divided by their sum, taking zero when both are absent and awarding half credit for ties. Transfer requires at least three genes in each program per fit and AUC of 0.70 or higher in every held-out tumor. This AUC concerns only separation of polarized public RNA groups. In the sections, the comparison uses summed L-associated divided by summed Q-associated molecules within the selected myeloid set. The R/S ratio is a change in the balance of RNA programs. Actual Ly6c2, Plac8 and C1qa/b/c were never measured here.

The [additional audit](myeloid_audit.json) followed evidence of Samhd1 dominance. This marker [can respond to interferon in murine macrophages](https://pubmed.ncbi.nlm.nih.gov/32270872/). [audit.py](audit.py) removes each feature, omits individual spatial blocks and compares shared strata of capture depth and IFN-module expression. It recomputes numerator and denominator by group. The analysis within 200 µm squares compares local cells with versus without detected Ccr2 or Mmp12 within depth bins. It weights both groups identically in each shared stratum by the harmonic mean of cell counts. Such comparisons may still mix differentiation, activation, RNA leakage, cell geometry and detection. A shift in L/Q alone cannot demonstrate recruitment or resistance.

The private `myeloid/` folder records the two additional receipts, raw count tables, marker sets and `audit.json`. The latter uses `single` for exclusive myeloid gate calls, `all_myeloid` for all passing that gate, `guard` for the separate guarded transfer and `both` for cells satisfying both `single` and `guard`. The `depth` and `matched_IFN` summaries report harmonically weighted rates per 10,000. The unadjusted `S` and `R` records contain original counts. All local results and caches remain private.
