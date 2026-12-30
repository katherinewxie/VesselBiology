# Stage II: vessel biology from whole-atlas vessel maps

Written 2026-12-23, before Method H was scored on held-out donors and before any vessel in the atlas was mapped or measured for this study. Reviewed by gpt-6.3-astra, which proposed Q1.
Exploratory. The two predeclared clinical questions (`configs/biology.yaml`) stay closed, and nothing here answers them.

**What ArborST adds.** Method H needs only DAPI, cell outlines and cell calls. It can draw walls in every 5K-panel region of the Steele atlas, not only the 23 regions with transcript files, and in the independent systemic sclerosis cohort GSE312932. A drawn wall allows two measurements that cell centers do not: *where along one vessel* a cell sits, and cells *per length of wall*. Earlier work here already showed that T cells, macrophages and F3 fibroblasts are enriched near vessels, so nearness alone is not a finding.

## Data

| Cohort | Role | Donors |
|---|---|---|
| Steele atlas, 5K panel. Primary regions; technical repeats and serial sections averaged within donor and state | Discovery | up to 17 |
| GSE312932, the same 4,993 genes | Replication of Q1, Q2 and Q4. Opened once, after the discovery results, code and directions are frozen. Earlier Stage II work already used this cohort for other questions | 10 (systemic sclerosis) |

A donor used to train Method H is mapped only by networks that never saw it. All others use the final networks. The 12 hSkin regions lack the 5K panel and are not used. Samples excluded in the atlas manifest (mixed donors, contradictory labels) stay excluded from state comparisons.

## Questions

| | Question | Primary measure | What would refute it |
|---|---|---|---|
| Q1 | On one vessel, do T cells gather on the stretches that macrophages cover? | Outer contour of each vessel cut into 25 um arcs. Log ratio of T cells within 15 um of macrophage-covered against bare arcs, against circular shifts of the macrophages along the same contour | Ratio within the shifted null, or explained by general cell density |
| Q2 | Does T cell cuffing depend on vessel width? | T cells within 15 um per 100 um of wall, slope on log width, within section and depth, venular profiles | Explained by depth, by merged outlines, or by local T cell density |
| Q3 | Does clinically clear skin keep inflamed vessels? | T cells per 100 um of wall, past-lesional or resolved against never-lesional skin of the same person. Also Q1 in clear skin | No consistent direction, or no excess over local T cell density |
| Q4 | Does the resident program of T cells rise with distance outside the wall? | Resident (ITGAE, CXCR6, ZNF683, ITGA1) among resident plus recirculating (CCR7, SELL, TCF7, LEF1) transcripts, slope over 0 to 60 um outside | No slope within CD4 and CD8 labels separately, or explained by RNA yield |

**Main test: Q1.** One primary test per question, two-sided exact sign-flip over donors, Holm over the four. AD and psoriasis are also shown apart. Q3 has at most 5 AD and 3 to 4 psoriasis pairs, so it can only show large, uniform effects.

**Secondary, no claims from these alone.** Other partners in Q1 (F3 fibroblasts, dendritic cells, mast cells, pericytes) and the genes of macrophages and T cells on shared arcs. Lesional, non-lesional, week 12, withdrawal and relapse. Macrophage maturation. Endothelial genes against width, which is weak evidence because width is partly built from endothelial calls.

## Rules

- Donor is the unit. Sections, vessels, arcs and cells are never replicates.
- Gene sets were fixed from outside knowledge. A gene leaves a set only if its rate in endothelial or mural cells exceeds a quarter of its rate in T cells, checked without looking at position.
- Controls: outlines moved to vessel-free tissue, cell yield, minimum cell separation, Method A outlines in the study sections, endothelial centers instead of walls, leave one donor out.
- Cells inside a vessel outline are left out. The section cannot show whether they were in the blood, in the wall, or above or below it, and Method H misses many lumens.
- An outline is a connected wall in one section, not a confirmed vessel. Gathering in space is not recruitment.
- Novelty is claimed only after a dedicated literature check.
