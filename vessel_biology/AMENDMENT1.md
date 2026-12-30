# Amendment 1, 2026-12-24

Written before any atlas vessel map existed and before any Stage II result was computed. The questions, primary measures and tests of PLAN.md are unchanged.

1. **Reading the DAPI image.** `maps.py` opened a TIFF in an environment without a TIFF reader and would have stopped at once. The CPU environment now writes the same page to a temporary `.npy`.
2. **Controls.** PLAN.md names the controls. `controls.py` fixes how they are computed.

| Control | Definition |
|---|---|
| Moved outlines | Every outline of four or more arcs, turned and flipped at random, put down in dermis at least 30 um from any drawn vessel and from each other. Three placements, pooled. Same measurement as Q1 |
| Centers, not walls | A vessel is the union of 5 um discs on blood endothelial cell centers, joined where closer than 20 um |
| Method A outlines | Study sections only, against Method H in the same areas |
| Cell yield | T cells and macrophages with at least 100 transcripts |
| Cell separation | T cells with a center under 10 um from a macrophage center left out. This removes real neighbors too and biases the answer toward no gathering |
| Few T cells | Vessels with one to three T cells, so that dense infiltrates do not carry the result |
| Labels | Cell types from the RNA classifier, as in the replication cohort |
| Other partners | The Q1 measure for macrophages minus the same for dendritic cells, F3 fibroblasts, mast cells and pericytes |
| Q2 | Same slope for cells that are not T cells, for T cells 30 to 60 um out, and for compact outlines (length under three widths) |

**How Q1 will be read.** A positive primary test alone means T cells and macrophages share stretches of wall. It is called *wall-specific* only if it also exceeds the moved outlines in a paired donor test (interval above zero). If the moved outlines show the same effect, the finding is general T cell and macrophage co-location, and is reported as that. It is called *macrophage-specific* only if it exceeds dendritic cells and F3 fibroblasts.

**How Q2 will be read.** An effect of width on T cells needs a slope above that of the other cells near the same walls.
