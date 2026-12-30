# Claims taken to replication

Written 2026-12-24, **after the atlas results** and before GSE312932 was measured for these questions, and before any data file of GSE347614 was downloaded.

## What the atlas showed

| Planned | Result |
|---|---|
| Positive control | Passed. Artery and vein genes are private to an outline in 17 of 17 donors |
| E1 adhesion, E2 interferon private to a vessel | Not supported inside endothelial subtypes (p 0.18 and 0.79) |
| E3 activation matched by a vessel's own fibroblasts | Not supported (p 0.49) |
| E4 macrophages carry artery or vein identity | Not supported (p 0.19) |

Leads found while looking, none planned:

| Lead | Fate |
|---|---|
| F3 fibroblasts carry artery or vein identity (17 of 17) | Dropped. Gone in cells over 12 um from vessel cells (p 0.22), so shared RNA can explain it |
| Fewer T cells beside muscular veins | Dropped. Gone once counted as a share of cells that are not vascular |
| Adhesion genes raised with no immune cell within 30 um but three or more at 30 to 60 um | Kept as description only. 11 of 16 donors, p 0.01 |
| Identity follows the vessel, interferon crosses to the next vessel | **Claim A** |
| Muscle-wrapped veins have their own endothelial program | **Claim B**, without CDH23 |
| CDH23 marks that endothelium | **Claim C** |

## Attempts to break claims B and C (`rivals.py`, atlas)

| Rival | Result |
|---|---|
| RNA shared from muscle or fibroblasts | Unlikely. All 14 genes are lower in the muscle cells and fibroblasts of the same veins than in the endothelium. CDH23: 26.7 against 0.4 and 0.3 per 10,000 transcripts |
| Any muscular vessel | CDH23 is 1.4 in muscular arteries. LMO2, GATA2, VEGFC, ANXA3, EDN1 and KCNN4 are as high there, so the program is only partly one of veins |
| Lymphatic vessels | PROX1 is 0.2. The program holds without outlines that touch a lymphatic cell, 13 of 14 donors |
| Valve endothelium | Not excluded. CDH23 is found in 1,879 of 3,277 endothelial cells and 78 of 111 muscular veins, which is too wide for valves alone, but 33 veins have none |
| Chance | Sides exchanged inside strata, 20 times: program -0.20 to 0.23 against 1.14 |

Known limits of claim A: it fails where vessels lie 400 um or more from the epidermis (p 0.062), and in 5 of 17 donors the interferon part points the other way.

Remaining planned screens (`planned.py`): macrophages (p 0.28) and T cells (p 0.65) ignore pericyte gaps. T cells rise in lesions equally beside arteries and veins (difference p 0.75).

## Novelty, as far as checked on 2026-12-24

- A and its range: not found as stated. Bystander interferon effects beyond 100 um and interferon niches are known.
- B: partly known. EPB41L3 and IL1R1 are described in arm-vein endothelium, CRTAC1 in vein valves, CYP1B1 in skin venules.
- C: no report found. A review of cadherins in human endothelium (doi 10.1007/s00018-018-2991-9) lists 24 and could not be read in full, and supplementary marker tables were not searched. Wording: "not previously reported, to our knowledge".

## Tests

`claims.py`, variant `main`, unchanged. One-sided exact sign flips over people, Holm over three, family-wise 0.05, in each cohort separately. The quarter in claim A, the genes of claim B and every threshold were chosen on the atlas.

- A person enters B and C with at least one muscular vein matched to a bare vein of the same section and depth band. Fewer than five people make a claim **not testable**, which is not a failure.
- GSE312932: ten people. It was opened before for other questions, so it counts as partial replication.
- GSE347614: seven people, samples of one person pooled. The authors' notebook gives the patients: irAE-SCLE1 and 2 are one, SCLE1 is one, SCLE2 and 3 are one. The smallest possible p is 1/128. Four are normal skin, where little interferon response is expected, so claim A has little power there. Biopsies may not reach deep veins.
- Label **replicated**: Holm p at most 0.05 in GSE347614. **Partly replicated**: in GSE312932 only. No gene, threshold or person is replaced afterwards.
- Cell labels in both cohorts come from the RNA classifier of the atlas. In the atlas the same classifier gave B in 10 of 11 donors and C in 9 of 11 (first version of the claims).

## Audit of GSE347614 before its test

200 random outlines, balanced over samples and width quarters, drawn on DAPI with endothelial cells marked and no result shown. At least 80% must be supported by endothelial cells and nuclei. Otherwise the cohort is technically inconclusive.
Only file handling (`fresh.py`: unpacking, image page, maps and tables with unchanged settings) and the audit pictures (`audit.py`) may be written after this point. Those two files are left out of the checksums for that reason.
