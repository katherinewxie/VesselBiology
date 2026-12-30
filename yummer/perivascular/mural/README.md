# Mural and stromal RNA near blood-wall profiles

This analysis accompanies the [combined research report](../../../reports/index.html). It compares one sensitive section (S, `yummer_tumor`) and one resistant section (R, `yummer_resistance`). The two labels come from the investigator. The drug, dose, sampling time, relationship between animals and assessment of response remain unknown. Spatial associations in these sections cannot establish a resistance mechanism.

## Study design

The [analysis plan](plan.json) precedes these new measurements. Several earlier tissue and cell contrasts were known. The [sensitivity plan](challenge.json), [native segmentation check](native_plan.json), [boundary analysis](territory_plan.json) and [candidate attribution](leads.py) describe follow-ups selected after examining the results. Keep them exploratory.

The principal measurement is the fraction of blood-wall profiles with two or more source cells whose nearest eligible mural-marker cell lies within 10 µm. The primary territory is the frozen tumor-rich mask. Profile anchors inside the mask determine the denominator. A profile consists of connected predicted wall pixels. It may span a territory boundary. Eligible cell centroids must be inside the territory and have neither a Method A blood call nor RNA evidence passing the response study's endothelial gate. Cells can lie near several profiles. A sensitivity check assigns each eligible cell to only its closest **included** profile, with ties resolved by profile index.

To assess marker abundance independently of profile number, the cell analysis instead measures density per mm² of observed tissue. For both cells and area, the nearest wall is chosen across the full supported section. Cell centroids are floored to the native image grid with 1 µm pitch. Bands are 0–25, >25–50, >50–100 and >100 µm. The main gradient compares 0–25 with >50–100 µm. Immediate means 0–10 µm. Areas are actual tissue pixels in each band, including cells with mixed or unresolved labels. Marker rates equal 10,000 times the total assigned marker count divided by all assigned counts for 5,006 genic targets in the same pool. Within-cell zeros remain in the denominator.

### What the labels mean

| Label | RNA definition |
|---|---|
| Mural | Kcnj8, Abcc9, Notch3, Gucy1a1, Des, Myh11, Cnn1 and Tagln, anchored by at least one of the first four |
| Channel | Same gate with a Kcnj8 or Abcc9 requirement |
| Contractile | Myh11, Cnn1, Tagln, Des, Myocd and Actg2, anchored by one of the first three |
| Stromal (`fibro`) | Col1a1, Col1a2, Lum, Pdgfra, Col14a1, Sfrp2 and Cxcl14, using the frozen response gate |
| Clean | Additionally exclude segments with tumor, T, NK, B or myeloid marker evidence |
| `fibro_only`, `mural_only` | Clean calls excluding the other main gate |
| `independent_mural`, `independent_fibro` | Alternative panels without the four mural anchors or the seven original stromal markers, respectively. The alternative mural gate retains several supporting contractile genes. |

Each main gate requires three molecules across two or more distinct genes and at least one anchor. The minimum fraction is 60 per 10,000 for mural and contractile panels and 100 per 10,000 for stromal panels. The primary markers can overlap another program. See `overlap_genes.tsv` before interpreting a marker within its own gate. The four major mural anchors and the seven stromal markers are absent from the primary blood-wall rule.

[The mouse cross-organ study](https://www.nature.com/articles/s41467-020-17740-1) and [mural-cell review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10482013/) support the use of complementary markers and caution about cell-type variation. Kcnj8 and Abcc9 support a pericyte-like interpretation. Contractile cells also include vascular smooth muscle cells and potentially activated stromal cells. Rgs5, Acta2, Myl9, Dcn and Col3a1 were absent from the Xenium panel. [A study of melanoma cell lines](https://www.nature.com/articles/s41388-025-03332-0) detected CSPG4 on the related YUMM1.7 line. [Mouse melanoma stroma data](https://pmc.ncbi.nlm.nih.gov/articles/PMC7242909/) and [perivascular fibroblast experiments](https://www.nature.com/articles/s41556-022-00918-8) motivate keeping matrix and contractile states distinct. These references cannot validate cell identities in these two sections.

### Sensitivity analyses

* [Profiles](profiles.py) uses integer pixel distances and an exact local background calculation. For a profile with m eligible neighbors in a stratum containing N eligible cells and K candidate labels, the probability of no label is C(N−K,m) / C(N,m). Multiply these probabilities over strata, subtract from one and average across profiles. Strata combine 400 µm fields with 12 depth bins. Recheck 200 and 800 µm fields. This expectation conditions on local marker abundance. It does not account for every feature of the local tissue or give independent profile-level tests.
* [Matching](match.py) maximizes the number of distinct pairs satisfying calipers and then minimizes squared relative log distances. Match source count exactly, area and contour within 1.5-fold, then add shape class and both the count and mean molecular depth of eligible neighbors within 1.6-fold after adding one. Report means before and after, remaining imbalance, and how many profiles had a counterpart.
* [Thinning](depth.py) includes only eligible cells with at least 200 or 400 counts, samples all gate genes without replacement jointly with a remainder category and evaluates 12 independent draws at each target. Eligibility, wall, position and profile denominators stay fixed. Additional checks remove any cell with endothelial core RNA, vary minimum distance, change gate stringency and omit each defining gene separately.
* [Native segmentation](native.py) checks vendor labels, pixel pitch and every segment area. It counts shared horizontal and vertical sides across and within chunks of the full 0.2125 µm raster. The main threshold requires a total of five shared sides between one eligible segment and a profile's source segments. The sides need not be contiguous. One and fifteen sides are sensitivity checks. The analysis excludes gap pixels inferred by the profile model. A shared edge depends on the vendor segmentation and cannot show wrapping, physical contact, vessel maturity, perfusion or structural coverage.
* [Spatial checks](robust.py) omit each occupied 400, 800 and 1,200 µm block in turn using all four combinations of half-width shifts. Cell counts follow centroids, area follows pixels and profiles follow anchors with the previously measured support label held fixed. Omission ranges measure sensitivity to local sampling. They have no interpretation as animal-level confidence intervals. Across sections, common strata have at least three cells in each sample and are weighted by the harmonic mean of the two cell counts. Local gradients use the same weighting with at least one cell per band and condition on spatial field. The depth bins cut at 50, 100, 200, 300, 450, 600, 800, 1,000, 1,250, 1,500 and 2,000.
* [Territory checks](territory.py) compare profiles in tumor-rich tissue and the remaining mixed tissue. A profile is assigned by its anchor. In the same-side analysis cells must stay on the same side of the tumor mask as the profile. A second stratification bins anchors by distance to the boundary. This depth split applies only to the anchor. The outside tissue is heterogeneous and the sensitive section provides almost no outside comparator.
* [Source attribution](leads.py) examines Igfbp3, Serpine2, Robo1 and co-measured genes. Partition rows are mutually exclusive. Other rows are overlapping diagnostics. In `source_gradients.tsv`, each contribution equals the assigned marker count in a group divided by the total genic count for the entire band times 10,000. Subtract outer contributions from near contributions within each section, then subtract S from R. Only rows with `partition=True` sum to the total. Contributions can have opposite signs. The separate raw molecule screen assigns position to individual transcripts and has different denominators.

### Public marker checks

[The dissociated YUMMER study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10527747/) provided the six GSE208205 libraries. The independent genes Rgs5, Acta2 and Myl9 check consistency without having contributed to the spatial assay. Only four cells meet the anchored mural criteria in those libraries, all with Rgs5 and Acta2, leaving very little evidence about classification accuracy. The matrix gate often coincides with the tumor program. [GSE129218](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE129218) provides normal skin with two hair-cycle stages. Six cells meet the reduced mural gate across both preparations. Skin has no exact shared Gucy1a1 or Itgam symbol. The skin analysis drops Gucy1a1 from the mural gate and avoids the competing immune labels. The initial combined reference code stopped on the unmatched Itgam symbol. The separate [skin script](skin.py) preserves that check in the tumor analysis and verifies the skin symbol set explicitly. The public data support a marker audit only and cannot calibrate recovery across assays.

## Reproduction on HPC3

Use an authorized checkout with the verified [whole-section](../../README.md), [tumor-rich](../../tumor/README.md) and [response](../../response/README.md) results. The native diagnostic needs access to the original Xenium directory via the environment variable `YUMMER_ROOT`. The public input files are those already verified for the tumor study. Preserve existing releases before regenerating files. Run from the repository root. Each array performs independent tasks in parallel with the XHX_LAB CPU account.

```bash
set -eo pipefail
umask 077
test -d "$YUMMER_ROOT"
export YUMMER_ROOT
mkdir -p runs/cache/yummer/perivascular/mural results/yummer/perivascular/mural
mural_job() {
    sbatch --parsable --wait --output=runs/cache/yummer/perivascular/mural/%x-%A_%a.log "$@"
}
mural_job --job-name=ym-mural --array=0-1 yummer/run.sbatch yummer.perivascular.mural.measure
mural_job --job-name=ym-muralpr --array=0-1 yummer/run.sbatch yummer.perivascular.mural.profiles
mural_job --job-name=ym-muraldepth --array=0-1 yummer/run.sbatch yummer.perivascular.mural.depth
mural_job --job-name=ym-muralmatch yummer/run.sbatch yummer.perivascular.mural.match
mural_job --job-name=ym-muralpublic --array=0-5%4 yummer/run.sbatch yummer.perivascular.mural.public
mural_job --job-name=ym-muralskin --array=0-1 yummer/run.sbatch yummer.perivascular.mural.skin
mural_job --job-name=ym-muralleads --array=0-1 yummer/run.sbatch yummer.perivascular.mural.leads
mural_job --job-name=ym-muralnative --array=0-1 yummer/run.sbatch yummer.perivascular.mural.native
mural_job --job-name=ym-muralregion --array=0-1 yummer/run.sbatch yummer.perivascular.mural.territory
mural_job --job-name=ym-muralrob yummer/run.sbatch yummer.perivascular.mural.robust
mural_job --job-name=ym-muraltest yummer/run.sbatch pytest -q -p no:cacheprovider yummer/perivascular/mural
mural_job --job-name=ym-muralcheck yummer/run.sbatch yummer.perivascular.mural.verify
```

[Verification](verify.py) checks the source chain, recalculates all regional marker sums against the original 5,006-gene matrices and checks nearest candidates independently with a reverse distance transform over profile pixels. It also checks mask areas, profile classes, native segment adjacency totals, calipers and marker attribution. `results/yummer/perivascular/mural/verification.json` contains portable file and code hashes. Raw and cache digests are retained separately in `runs/cache/yummer/perivascular/mural/audit.json`. The compact outputs are `summary.json`, `focus.tsv`, `source_gradients.tsv`, `public.tsv` and `overlap_genes.tsv`. Adjusted tables use A and B for S and R when contrasting sections, and for near or immediate and outer, respectively, when contrasting positions locally. Keep private results, caches and logs inside the authorized workspace. Follow [the reporting guide](../../../reporting/README.md) for the combined HTML build.
