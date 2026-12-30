# Vessel ensembles: is each skin vessel its own inflammatory unit?

Written 2026-12-24, before any quantity below was computed. Exploratory in the atlas. The two clinical questions of `configs/biology.yaml` stay closed.

**Known beforehand.** Earlier work here showed that venules with T cells nearby carry more SELE, ICAM1 and VCAM1 (branch `claude`), and that T cells neither avoid nor prefer pericyte-covered arcs (atlas, 17 donors, p 0.65, `outputs/vessel_biology/atlas/controls.json`). Pericyte gaps are therefore a known null for T cells and not a primary question. A brain atlas reports artery-to-vein cell ensembles ([Cell 2026](https://doi.org/10.1016/j.cell.2026.07.007)), so zonation of neighbors is not a new concept.

## Choosing the questions

Scored 1 to 5, following Fischbach and Walsh (likelihood of a clear answer, impact if true).

| Idea | Likelihood | Impact | Use |
|---|---|---|---|
| Endothelial states belong to a vessel, not only to a neighborhood | 4 | 4 | E1, E2 |
| A vessel's state is matched by its own surroundings more than by those of the next vessel | 3 | 5 | E3 |
| Macrophages carry the artery or vein identity of their vessel | 3 | 4 | E4 |
| Immune cells at pericyte gaps | 1, already null for T cells | 3 | Macrophages only, secondary |

## Data

| Role | Cohort | Donors |
|---|---|---|
| Discovery | Steele atlas, 94 maps | 17 |
| Partial replication, opened before for other questions | GSE312932, systemic sclerosis | 10 |
| Fresh test, unopened | GSE347614, normal skin and cutaneous lupus | 7 people in 9 samples |

## Estimator

For cell i with n transcripts and x of gene g, the residual is r = x - n p. Here p is the rate in its stratum: section, endothelial subtype (or cell type) and distance to epidermis (0-150, 150-400, over 400 um). For a class of cell pairs, similarity is sum(w r_i r_j) / sum(w n_i n_j p_i p_j). It estimates the squared coefficient of variation of the true rate that the two cells share. Counting noise is independent between cells and cancels. Programs use the sum over genes of r / sqrt(p), divided by the number of genes, on n_i n_j.

*Same* pairs sit on one outline. *Different* pairs sit on two. Both are 20 to 60 um apart, in one stratum, compared inside 10 um distance bins with the same bin weights. Cells closer than 20 um are never compared, because neighbors share transcripts. Each cell gets the same total weight, so large vessels do not dominate. **Private similarity = same - different.** Donor is the unit.

## Questions

| | Question | Primary measure | What would refute it |
|---|---|---|---|
| E1 | Does the adhesion program belong to the vessel? SELE, SELP, VCAM1, ICAM1 | Private similarity over endothelial cells, minus the median of 200 random gene sets matched for rate | Not above random sets, or gone with endothelial centers in place of outlines |
| E2 | Does the interferon program? CXCL9, CXCL10, CXCL11, GBP1, GBP5, STAT1, IRF1, IDO1, MX1, IFIT1, IFIT3, IFI44L, OAS1 | Same | Same |
| E3 | Is a vessel's activation (E1 and E2 genes) matched by its own fibroblasts more than by those of the next vessel? Fibroblast genes: CCL19, CXCL9, CXCL10, CXCL11, VCAM1, IL33, STAT1, GBP1 | Cross similarity of an endothelial cell and a fibroblast whose nearest outline is the same or another, 20 to 60 um apart | No excess, or explained by spillover or by T cells |
| E4 | Do macrophages carry the artery or vein identity of the nearest vessel? | Score trained on all other donors, area under the curve in the donor left out. Genes with a higher rate in endothelial, mural or fibroblast cells are not used | 0.5, or no better than matched depth and region |

Two-sided exact sign-flip over donors, Holm over the four. **Positive control:** arterial (GJA5, HEY1, SOX17, EFNB2, DLL4, NOTCH4, CXCL12) and venous (SELP, CCL14, PLVAP, EPHB4) genes must be private when subtype is left out of the stratum. If they are not, the estimator does not work and nothing is read.

**Screens, no claims by themselves.** Private similarity of every gene in endothelial cells and pericytes. Modules among them. Genes of fibroblasts, T cells and pericytes near arteries against veins. Lesional against non-lesional skin of one donor. Macrophages on pericyte-poor arcs.

## Rules

- A lead must also hold with: pairs over 30 um apart, cells with 100 or more transcripts, skin over 150 um from the epidermis, endothelial centers as vessels, labels of the RNA classifier, each donor left out, and each disease alone in direction.
- At most three claims go to replication, each with one direction and one one-sided test, Holm corrected, frozen by checksum before GSE312932 is measured and before GSE347614 is downloaded.
- GSE347614 first passes an audit of 200 random outlines, judged without any result.
- An outline is a connected wall in one section. Two outlines may be one vessel out of plane, which makes private similarity too small, not too large. Similarity is not cause.
- Novelty is claimed only after reading the closest papers.
