# Amendment 4, 2026-12-24

Written after both cohorts were seen, and **before any file of a third cohort was downloaded**. gpt-6.3-astra proposed the rule. The endpoint below was frozen before the endothelial-center control on the existing cohorts was run.

## Outcome of Amendment 3

Neither macrophage program replicated under the frozen rule. They are not tested again.

## One hypothesis for a third cohort

Beside wider blood vessel outlines, T cells make up more of the nearby cells that are not vessel cells. Exploratory in the atlas and in GSE312932. An earlier version of the contrast was fixed in Amendment 1 (reference cells included mural cells and had no transcript minimum). The version below was chosen afterwards.

| | Rule |
|---|---|
| Cohort | [Zenodo 20388043](https://zenodo.org/records/20388043), Xenium Prime 5K, 12 dermatomyositis, 4 cutaneous lupus and 3 healthy skin biopsies, open licence |
| Population | All eligible dermatomyositis and lupus donors, equal weight. Patients are identified from metadata first. Healthy samples are described only |
| Vessels | Method H final networks, unchanged settings, all outlines of at least 40 um2, no venular restriction |
| Cells | RNA classifier unchanged, at least 30 transcripts, center outside and within 15 um of the nearest outline |
| Reference | All such cells except T, BEC, low, Pericyte and SMC |
| Statistic | `width.slopes`: slope for T cells minus slope for reference cells on log2 width, within region and depth. Mean over donors |
| Test | One-sided exact donor sign-flip, alpha 0.05, one hypothesis |
| Eligible donor | At least 20 T cells and 20 reference cells beside outlines, both slopes finite |
| Minimum | 12 donors, with at least 8 dermatomyositis and 3 lupus. Fewer is inconclusive |
| Also required | At least 80% of donors positive, and both disease means positive |

**Technical gate, before any width result is computed.** The third cohort is probably fixed in paraffin, and Method H was trained on frozen skin. 200 random outlines, balanced over width quarters and samples, are judged without cell types on endothelial support, merging and enclosed stroma, together with the same audit in GSE312932. At least 80% supported in every width quarter, and merging or enclosed stroma at most 10 percentage points worse than in GSE312932. If this fails, the transfer is technically inconclusive and nothing is tested.

Compact outlines, vessels of four or more arcs, endothelial centers, moved outlines, macrophages as reference and the separate slopes are descriptive and cannot rescue a failed test.
