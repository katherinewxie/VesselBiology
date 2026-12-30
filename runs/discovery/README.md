# Stage II spatial observation record

[Findings](../../reports/index.html#biology) · [Tissue viewer](../../reports/index.html#dx-tissue) · [Design and reproduction](../../discovery/README.md) · [Browser instructions](../../reporting/README.md) · [Clinical decision](../biology/status.md)

## Scope

The investigator requested hypothesis generation conditional on the blood vessel profiles from Stage I. We used the frozen donor-excluded geometry A results. The new study keeps all 20 sections from eight people and pools visits and tissue categories within donor. The additional nine people are disjoint from these eight, but they come from the same published atlas. They provide evidence about proximity to endothelial centers without independent verification of a wall. No disease or treatment effect was estimated. The two clinical qualification decisions are unchanged. These unblinded figures are for investigator review only.

The [exploration plan](../../discovery/plan.json) and [input hashes](plan.json) were recorded at 21:29:39 UTC on 20 December 2026 after inspection of assay information and before computing the primary wall comparisons. The published atlas informed the hypotheses. The additional donor analysis began separately. Treat all comparisons as exploratory. The family of 18 uses exact two-sided donor sign tests with both BH and Holm adjustment. All follow-up analyses of shared-profile position, immune composition around fibroblasts, epithelial context, molecular abundance and paired profiles are descriptive. We retained negative findings and checks with insufficient support.

## Findings to carry forward

1. Among T cells and macrophages the within-tissue increase in T-cell share was +13.4 percentage points (95% donor interval +6.9 to +21.1). It was positive in all eight donors. All nine additional donors showed the same direction, with a mean of +17.3 points. Both populations had increased density near the wall. This direct balance is a post hoc comparison.
2. Among fibroblasts the F3 fraction rose +19.9 points. At 1,234 shared profiles the F3 group averaged 6.1 µm closer than the other fibroblasts. Relative ordering recurred with endothelial centers. Among nearby fibroblasts with T cells or macrophages, T-cell share differed by −0.2 points (−4.3 to +2.7) between F3 and other fibroblasts in matched profiles and radial bands. The data leave preferential association or recruitment unresolved.
3. The near–far difference in F3 share was 15.5 points larger farther from an epithelial mask. Requiring the same small tissue area for both contexts reduced this to 3.8 points (−4.2 to +11.5). The additional donors retained a positive difference under that restriction. This third lead is more sensitive to the spatial scale and cell mixture.

The estimates do not establish anatomical depth, vessel identity or a signaling mechanism. Two primary scans, small donor counts and shared RNA annotations limit generalization. The [report](../../reports/index.html#dx-family) includes the complete family and measurement checks. The [methods guide](../../discovery/README.md) describes the prior literature, biological interpretations, filters and denominators.

**Pause for review.** Keep the first two hypotheses for a predeclared comparison in independent tissue. Measure T-cell and macrophage balance and within-profile F3 distance using independent cell labels. Compare reviewed contours and endothelial centers on the same cells. This can determine whether precise wall placement adds information beyond endothelial proximity. No additional search in these donors or clinical model fitting is planned.

## Computation

All study jobs used the HPC3 standard CPU partition under XHX_LAB. The cluster-provided Miniconda module and the existing project environment supplied Python. The investigators' original RNA data, cell crosswalks, acquired stains and temporary arrays stay outside this delivery. The generated site embeds aggregate records and selected registered crops with study-specific codes. Keep it in an authorized location.

| Output | Slurm submission IDs | Verification |
|---|---|---|
| RNA and barcode labels | 60828501, 60828529, 60828550, 60828554 | [Identity audit](../../discovery/LABELS.md) and [aggregate record](../../results/discovery/labels.json) |
| Primary and alternate placements, sections and donor summaries | 60830299–60830302 | [All estimates](../../results/discovery/effects.tsv), [donor rows](../../results/discovery/donors.tsv), [bands](../../results/discovery/bands.tsv), [sensitivity](../../results/discovery/sensitivity.tsv) |
| Independent numerical replay | 60830304 | [540 section comparisons, 210 donor comparisons, 526 sensitivity summaries and 40 null checks](../../results/discovery/verify.json) |
| Different donors and control checks | 60828535, 60828610, 60828729, 60828764, 60828790 | [Trial](../../results/discovery/atlas.json), [verification](../../results/discovery/atlas_verify.json), [extra contrasts](../../results/discovery/atlas_extra.json) |
| Protein and tissue windows | 60828827, 60828887, 60828987, 60830303, 60830311–60830312 | [Stain quality](../../discovery/PROTEIN.md), [measurements](../../results/discovery/protein.json), [window metadata](../../results/discovery/views.json) |
| Paired profiles, contact and displacement | 60830307–60830310 | [Profile controls](../../results/discovery/adhesion.json) and [other post hoc checks](../../results/discovery/posthoc.json) |
| Exact segment and region checks | 60830600, 60830719, 60830759 | [Supported area and RNA audit](../../results/discovery/area_check.json) |
| Q20 RNA coordinates | 60830570–60830571, 60830408, 60830434 | [Pixel centers](../../results/discovery/molecules.json) and [native coordinates](../../results/discovery/transcripts.json) |
| Distance comparison at a common profile | 60830403–60830405 | [Plan](../../discovery/ordering_plan.json) and [results](../../results/discovery/ordering.json) |
| Epithelial proximity | 60830652–60830654, 60830761 | [Wall](../../results/discovery/context.json), [centroid](../../results/discovery/atlas_context.json) and [relative effects](../../results/discovery/context_scale.json) |
| Epithelial controls within 250 µm squares | 60830815, 60830834 | [All settings](../../results/discovery/context_local.json) and [same samples under original weights](../../results/discovery/context_selection.json) |
| Immune neighbors by fibroblast state | 60830879–60830881 | [Plan](../../discovery/neighbors_plan.json) and [joint occupancy and composition estimates](../../results/discovery/neighbors.json) |
| Complete regression suite | 60830923 | 728 tests passed with Firefox enabled, including the archived pipeline |
| Separate numerical replay | 60830960–60830961 | [Results of rerunning all 20 wall sections and 22 additional samples](replay.json) |

## Audit details

The first execution and the rerun after source cleanup produced identical primary, donor, band and sensitivity tables and the same compressed image archive. The seven associated analysis records agreed after excluding changed source and run metadata. In a separate execution of the spatial follow-ups, seven JSON files matched byte for byte, including the cell ordering, immune neighbors and five epithelial context records. All native-coordinate RNA positions, counts and numerical estimates agreed. This checks reproducibility on the same source tissue. It supplies no new independent subjects.

The segment replay checked all 78,564,938 supported pixel centers. All eligible area assignments and band decisions agreed and none overlapped between sections. Of 121,235,669 genic Q20 rows, 70 lay outside the native images. No affected row was CCL19, CD3E or CD3G. The spatial calculations exclude invalid positions before integer conversion. The original cell tables retain 64 affected rows with an existing cell assignment. Removing these in memory left the capture bins, 143 matched profile pair uses in the affected sections and all biological estimates unchanged. The largest change to a mean RNA depth diagnostic across the nine pairing settings was 0.01042 molecules per source.

The [protein record](../../discovery/PROTEIN.md) documents the damaged strip discovered during the first extraction. Two new requests for the same range gave identical decodable bytes. The checked reader recovered that strip and reread all tiles. We preserved the failed acquisition. In a separate review, the independent image check was corrected for XML decoding and interpolation coordinates. The final pixel check agreed within rounding. Several early test runs exposed synthetic fixtures with invalid probabilities, floating-point equality assumptions, mistaken stratum membership or Arrow null handling. Corrected tests and positive controls passed. A missing displacement series and repeated HTML control IDs caused two early report checks to fail. The final renderer marks the unavailable series explicitly and gives every element its own ID.

## Verification commands

Follow the [analysis guide](../../discovery/README.md) to generate the individual stages first. For the separate replay, run from the repository root with the authorized analysis caches available.

```bash
set -e
array_id=$(sbatch --parsable --wait --array=0-24%7 --cpus-per-task=2 --mem=10G visual_review/review.sbatch runs/discovery/replay.py)
sbatch --parsable --wait --cpus-per-task=1 --mem=6G visual_review/review.sbatch runs/discovery/replay.py --finish "${array_id%%;*}"
```

The [replay script](replay.py) uses a separate cache under its array ID. It compares positions, per-section results, aggregate measurements, counts and intervals. The native RNA section comparison excludes execution times, Slurm identifiers and memory usage. Aggregate verification excludes only the dependent private receipt hash. The optional `--archive` switch on the second command also compares against this workspace's retained first execution, which preceded source cleanup. Its private copies are unnecessary for the new section replay.

Follow the [browser guide](../../reporting/README.md) for the canonical HTML, loopback and isolated rebuild. The following optional checks reproduce the smaller phone, tablet and laptop viewports in this edition and compare the report with the evidence on disk. Omit `--screenshots` on a checkout without the PNG caches.

```bash
set -e
sbatch --parsable --wait visual_review/review.sbatch runs/discovery/layout.py --render
sbatch --parsable --wait --array=0-4 visual_review/review.sbatch runs/discovery/layout.py
sbatch --parsable --wait visual_review/review.sbatch runs/discovery/layout.py --collect
python3 -B runs/discovery/check.py --screenshots
```
