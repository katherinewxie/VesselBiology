# Amendment 3, 2026-12-24

**Written after the atlas results of Q1 to Q4 were seen**, and before the systemic sclerosis cohort (GSE312932) was mapped into tables or measured. Everything here is exploratory in the atlas. gpt-6.3-astra reviewed the results and proposed the replication rule.

## What the atlas showed

Q1, Q2 and Q3 gave no effect. Q4 passed its planned test, but `followup.py` shows that it disappears once T cells within 30 um of epithelium are left out, and that moved outlines give the same slope. It is reported as explained by the epidermis, not as a vessel effect. Dendritic cells share stretches of wall with T cells in 17 of 17 donors, but no more than around moved outlines (`partners.py`).

## New screen and candidates

`zones.py` screens every gene for a change with distance from the wall within eight cell types, over 30 um from epithelium. Genes of three programs moved together. `programs.py` turns each into a share against reference genes of the same cell type, so that RNA from vessel cells cannot create it, and applies stricter controls: moved outlines at least 60 um from any vessel, within one vessel, within crowding, within yield, first 10 um left out, two sets of cell labels, each gene alone and left out.

| Program | Genes | Reference | Atlas | Goes to replication |
|---|---|---|---|---|
| Macrophage scavenger | CD163, SIGLEC1, MARCO, LGMN | CD14, CSF1R | Rises away from the wall, all controls passed | Yes, direction + |
| Macrophage antigen presentation | CLEC10A, CIITA | CD14, CSF1R | Falls away from the wall, all controls passed | Yes, direction - |
| T regulatory | FOXP3, IL2RA, CTLA4, TNFRSF18 | CD3E, CD3G, CD2, CD5 | Rises at walls in 17 of 17 donors, not clearly more than around moved outlines | No. Reported as secondary |

## Replication rule, fixed now

- Cohort: the ten GSE312932 donors, cell labels from the RNA classifier, `programs.py ssc`, unchanged code.
- For each of the two programs: one-sided exact donor sign-flip of the slope at walls, and of walls minus moved outlines, in the direction above. The program's p is the larger of the two. Holm over two programs, family-wise 0.05.
- At least eight donors with both slopes, and at least 80% of donors in the expected direction at walls. Fewer donors means inconclusive. No program, gene, threshold or donor is replaced afterwards.
- Q1, Q2 and Q4 are also repeated there as first planned, for completeness.

The cohort is one disease with ten donors. It was used in earlier work of this repository for other questions, so the lock covers these questions only.
