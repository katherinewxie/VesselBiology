# Follow-up plan for the vascular screen

Written 2026-12-21, **after** the depth-matched screen (`results/vascular/screen_contrasts.tsv`) and the
transcriptome screen (`results/vascular/expression.tsv.gz`) were seen, and **before** any test below was run.
Everything here is exploratory. The screens generated the claims, so the primary cohort cannot confirm them.
No patient-level estimate is authorized by this work, and the frozen Stage I/II decision files are not touched.

Unit of inference: donor. Primary contrast: paired within donor. Sections are never counted as replicates.

| Claim | Direction seen in the screen | Follow-up tests | What would refute it |
|---|---|---|---|
| H1 Pericyte CCL26 is a type 2 readout that IL-4Ra blockade switches off | Post-L and Post-NL down | AD and psoriasis separately; the methotrexate donor (BK27) separately; which cell types hold CCL26 transcripts; relation to IL13+ T cells nearby | Same fall in psoriasis; transcripts mostly in other cells; result carried by one donor |
| H2 After treatment T cell cuffs persist on a subset of venules that keep SELE / NF-kB activity, while the average venule normalizes | Post-NL T load up; venule genes near 0; SELE higher on cuffed venules | Within-section contrast at matched depth; venular cells with no T cell nearby; T cell gene spill check; same test in NL and L; label permutation within section and depth | Effect lost in cells away from T cells, or no larger than under permutation |
| H3 Lesional pericytes gain a matrix state (COL4A1, EGFL6, ECEL1, TDO2) and lose ADRA2B, and this reverses with treatment | L-NL and Post-L opposite | Counts and detection per donor; AD and psoriasis; endothelial spill check; technical cohorts; SSc and healthy skin where the genes are present | Too few transcripts; not reproduced in the technical cohorts |
| H4 The papillary plexus loses capillary identity without losing endothelium | VE4_Cap share down, BEC density unchanged | Label-free capillary score; unit size and density; depth-matched; gap 2 and 8 um | Only the published label moves, or result depends on the gap |

Robustness for every claim: leave one donor out; drop recorded donor holds (BK21, BK22, BK25); BK27 excluded.
Technical cohorts (replicate, validation, serial) come from the same donors and test reproducibility only.
Independent cohorts: GSE312932 (SSc, no controls) and Ji et al. MERFISH (healthy skin), only where the gene was measured.
