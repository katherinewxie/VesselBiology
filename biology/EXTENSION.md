# Could Xenium-only sections close the coverage gap?

**Potentially for baseline lesional AD. The dupilumab comparison would still
fall short.** Six baseline donors are possible under a favorable technical
scenario. Five pairs carry concordant dupilumab labels. Both planned analyses
need six donors and the treatment analysis needs six verified pairs. An
additional independently cleared dupilumab course would therefore be needed
even if all five candidate pairs passed review.

These are planning bounds on a specific metadata screen, conditional on
verification of every required sample and independently qualified measurements.
The [current cohort](COHORT.md) has zero qualified biological estimates. The
[extension inventory](../results/biology/extension.json) examines neither
expression nor patient outcomes. No new files were downloaded. No new
prediction, tissue or clinical QC has been performed on the proposed material.

## What changes with additional coverage?

L denotes baseline lesional AD, N baseline non-lesional AD and W week 12.
Every entry counts unique donors. The L and L/N columns include all later
therapies. W/L, W/N and triad columns require a concordant dupilumab label.
The historical triad qualification scope remains separate from the primary
W/L comparison, which requires no N visit.

| Inventory | L | N | W, all therapies | L/N | W/L | W/N | L/N/W |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current held-out maps, before donor holds | 5 | 0 | 2 | 0 | 1 | 0 | 0 |
| Current held-out maps, after holds | 3 | 0 | 2 | 0 | 1 | 0 | 0 |
| Add candidate records from single-section regions | 5 | 3 | 5 | 3 | 3 | 2 | 2 |
| Also separate the three shared regions successfully | 6 | 6 | 6 | 6 | 5 | 5 | 5 |

**For baseline concentration**, the three additional possible donors are
BK18, BK20 and BK24. BK24 needs separation of a shared region. BK27 can
contribute to a verified baseline study regardless of subsequent drug. If
that baseline were unusable, this screen would yield only five donors.
Any one loss among the six would leave baseline support insufficient.

**For the paired comparison**, BK23 has both visits among the old maps.
Single-section regions could add BK20 and BK39. Separating shared tissue
could add BK18 and BK24. BK27 is excluded because Table 2 and the atlas
agree on methotrexate. A complete set of 18 candidate rows would give at
least one option with matching slide, run, software and panel within each
of the five potential pairs. Those options include alternative baseline
material for BK39. A smaller acquisition limited to missing visits need
not preserve this property. Matching acquisition labels alone does not
resolve timing, tissue handling or batch effects.

## Donor-level inventory

Current counts are held-out section counts before donor holds. Additional
columns count concordant Xenium-only Table 3 records **before** those holds.
A star marks a record from a region reported to contain two tissue sections.
Values are unique per donor and visit after the metadata filters. Only the
six unheld rows enter the extension scenarios.

| Donor | Current L / N / W | Extra L | Extra N | Extra W | Disposition and limiting evidence |
|---|---:|---:|---:|---:|---|
| BK18 | 0 / 0 / 0 | 1 | 1 | 1* | New donor. The N row has one accepted coordinate link among competing candidates. W shares a region. |
| BK20 | 0 / 0 / 0 | 1 | 1* | 1 | New donor. The W row has one accepted coordinate link among competing candidates. N shares a region. |
| BK21 | 3 / 0 / 0 | 1 | 1 | 1 | Hold. A reused block stem spans L and W. Added rows cannot resolve the conflict. |
| BK22 | 0 / 0 / 0 | 1 | 1 | 0 | Hold. Development donor with an identity conflict. W has no accepted coordinate link for the publication row. |
| BK23 | 1 / 0 / 1 | 1 | 1 | 1 | Existing donor. N could add a baseline comparison. Further L and W levels do not add a donor. |
| BK24 | 0 / 0 / 0 | 1* | 1* | 1 | New donor. Physical separation determines whether L and N can be measured independently. |
| BK25 | 0 / 0 / 0 | 1 | 1 | 1 | Hold. Identity conflict with BK22. Of ten unpaired W rows, two lack accepted links and seven lack corroborating donor and visit metadata. |
| BK27 | 1 / 0 / 1 | 1* | 1* | 1 | Existing donor. Methotrexate. Consider only for a separately verified baseline comparison. |
| BK30 | 2 / 0 / 0 | 0 | 0 | 1 | Hold. Two baseline statuses conflict with the respective atlas time labels. A block stem also spans L and a different post-treatment visit. |
| BK39 | 1 / 0 / 0 | 1 | 1 | 1 | Existing donor. W could add a pair. An extra L record permits a within-batch option. |

The 51 Table 3 rows outside paired protein coverage comprise 14 L, 14 N and
23 W records. The screen first removes 12 hSkin_v1 rows, including one each
at L, N and W for BK18, BK20, BK21 and BK27. That design lacks PECAM1,
required for the frozen RNA inputs. Of 39 hAtlas_v1.1 rows, three have no
accepted atlas coordinate link. Nine more lack concordant donor, treatment
or visit metadata. This leaves 27 concordant rows. Removing all rows of
BK21, BK22, BK25 and BK30 leaves 12 rows in single-section regions and six
rows in three shared regions. A unique atlas match helps identify a sample.
It cannot assign every pixel of a mixed region to a physical section.

## Acquisition planning

These scenarios overlap. Sizes are decimal GB of additional archived files
according to the **frozen Stage I inventory**. A shared region counts once,
including when its other tissue would fall outside the requested contrast.
These totals exclude any new validation, tissue annotation, temporary storage
or derived data. They do not measure present server availability or download
speed.

| Possible scope after donor holds | Target rows | Unique regions | Additional GB |
|---|---:|---:|---:|
| Missing L visits only | 3 | 3 | 0.814 |
| Missing L and primary W visits | 7 | 7 | 2.495 |
| Missing primary visits and missing N | 13 | 11 | 3.669 |
| All concordant single-section records | 12 | 12 | 3.157 |
| All concordant records including shared regions | 18 | 15 | 4.703 |

The size check uses eight entries per archive region. They are the experiment
and panel metadata, QC summary, focused DAPI plane, cell table, cell and
nuclear boundaries, and transcript table. The metadata inventory lists all
eight for the 15 regions and records 33 of 120 files as previously verified.
No region in the proposed set was completely cached. File presence leaves
content, input calibration and segmentation quality to be checked.

## Requirements before biological use

1. Resolve the actual exposure, baseline treatment history, sample identities,
   elapsed time and matched site with independent documentation. Retain donor
   holds until the conflicts are independently resolved. Repeated levels
   cannot replace another donor.
2. Confirm independence and broad applicability of the measurement against
   blinded readers. The current protocol requires registered condition
   coverage. Xenium-only tissue cannot supply independent same-tissue protein
   validation. An extension would require suitable independent evidence and a
   prospective plan for transferred support. Do not substitute an absence of
   protein measurements for a negative reference.
3. Check local DAPI orientation, coordinate scales, polygon and transcript
   coverage, compartment masks, tissue separability, technical losses and
   batch effects. The additional unheld samples use Xenium software 3.0.0.15
   or 3.1.0.4 while the held-out maps use 3.3.0.1. Validate this processing
   shift and the specific panel files before any new inference.
4. Use the existing donor-excluded fold for prior donors and the predeclared
   unseen-donor policy for BK18, BK20 and BK24 only after qualification.
   Keep thresholds fixed across visits and levels. Require common biological
   support, adequate counts and the same donor weighting as in the
   [analysis plan](../configs/biology.yaml).

## Reproduction

The [worker](extension.py) verifies the prior audit and Stage I receipt chain.
It reads a restricted set of metadata columns, including file names, sizes
and cache status from the inventory. It opens no tissue, cell or transcript
files. From the repository root on HPC3, after the cohort audit, run

```bash
sbatch --parsable --wait --time=00:10:00 visual_review/review.sbatch -m biology.extension
```

The sealed [extension record](../results/biology/extension.json) preserves the
input digests, all scenario denominators, per-donor inventory and byte counts.
Keep source linkage records private.
