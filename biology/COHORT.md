# Stage II cohort and tissue coverage

The [sealed audit](../results/biology/coverage.json) is a check of study records,
laboratory metadata, tissue support and donor-excluded map availability. **Neither
biological question has a qualified cohort.** No cell identities, expression data,
patient outcomes or effect estimates enter this audit.

## Which samples are available?

The [publication and archive](https://doi.org/10.1038/s41591-026-04738-3)
describe a larger study than the same-tissue, registered, donor-excluded
reconstruction experiment. The worker checks the pinned article Methods and
[supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-026-04738-3/MediaObjects/41591_2026_4738_MOESM1_ESM.pdf).
It reads only the donor and treatment columns of Table 2 on p. 46 and verifies the
151 sampling rows of Table 3 on pp. 47–55 against the Stage I ledger. The Methods
describe 6 mm punches, 10 µm fresh-frozen AD and psoriasis sections, and 5 µm
FFPE healthy sections. Section thickness and field depth are different quantities.

| AD visit | Table 3 rows / donors | Same-tissue components / donors | Registered sections / donors | Held-out sections / donors |
|---|---:|---:|---:|---:|
| Baseline lesional (L) | 30 / 10 | 16 / 6 | 15 / 6 | 8 / 5 |
| Baseline non-lesional (N) | 15 / 10 | 1 / 1 | 1 / 1 | 0 / 0 |
| Week 12 (W) | 25 / 10 | 2 / 2 | 2 / 2 | 2 / 2 |

**Direction 1.** Baseline L has five held-out donors, below the planned minimum
of six. Three have no recorded donor-level hold. Subsequent drug assignment is
irrelevant to whether a sample represents baseline L. We cannot independently
verify prior treatment, washout or untreated status. The sole registered N
sample belongs to development. No matched L/N comparison is available on the
held-out maps. No psoriasis lesional sample has a held-out map. The six
non-lesional psoriasis sections have two donors and unresolved timing.

**Direction 2.** Intersect W and L within each donor independently of N. Two
donors have held-out W and L maps, BK23 and BK27. Only BK23 has a dupilumab
label in both sources. No course has independently verified delivery, timing
and site matching. The [prospective plan](../configs/biology.yaml) requires
six pairs. The earlier [Stage I protocol](../configs/protocol.yaml) also
describes a qualification scope based on matched L, N and W. The audit
retains that separate constraint as `legacy_triad`. There is no complete
triad on the registered set. Requiring N would incorrectly discard
observed L/W coverage when describing this primary contrast.

## Candidate-specific checks

The [candidate ledger](../results/biology/direction2/candidates.tsv) contains
one row per public candidate. The [visit inventory](../results/biology/direction2/inventory.tsv)
has three rows per candidate. The [overlap table](../results/biology/direction2/overlap.tsv)
counts unique donors, including subjects represented through multiple levels
or provisional biopsy keys only once per contrast.

| Public candidate | Held-out L / N / W | Why the clinical record remains open |
|---|---:|---|
| BK18 | 0 / 0 / 0 | No held-out maps. One published N row has multiple release candidates. |
| BK20 | 0 / 0 / 0 | No held-out maps. One published W row has multiple release candidates. |
| BK21 | 3 / 0 / 0 | A block stem spans L and W. The three held-out sections do not supply three donors. |
| BK22 | 0 / 0 / 0 | Development donor. One component quarantined for conflicting identity, seven L and one N registered only for development. No explicit W time in donor-labeled atlas records. |
| BK23 | 1 / 0 / 1 | Both sources list dupilumab. This is the sole candidate pair with that label. Its registered validation samples lack direct drug and visit annotations. |
| BK24 | 0 / 0 / 0 | No held-out maps. |
| BK25 | 0 / 0 / 0 | Identity conflict with BK22. Extra W levels do not provide independent patients. |
| BK27 | 1 / 0 / 1 | Both sources list methotrexate. Excluded from dupilumab comparisons. A repeated numeric L level is not counted as another donor. |
| BK30 | 2 / 0 / 0 | A block stem spans L and another post-treatment visit. Atlas L and N time labels conflict with the site-status fields. The day 14 record cannot substitute for W. |
| BK39 | 1 / 0 / 0 | Baseline L only among held-out sections. |

The broad published location is lower back/buttock for all ten sets. This does
not identify a precisely matched treated site. Nine donors have concordant
dupilumab labels. Of those nine, five lack the recorded block, time or donor
conflicts. Absence of a conflict is insufficient evidence of clinical eligibility.
The [processed atlas](https://cellatlas.io/spatial-skin-atlas) offers donor-level
corroboration. The validation labels on the actual held-out maps have no direct
therapy or visit fields. No exposure is inferred from the visit name. Remission,
pre-recurrence, relapse, other post-treatment, healthy and psoriasis records
remain separate in [condition coverage](../results/biology/direction1/coverage.tsv).

## Interpreting coverage and processing

- `published_rows` counts Table 3 entries. `provisional_biopsies` counts
  distinct block and visit combinations, a ledger convention pending clinical
  verification. Numbered levels count distinct numbers **within** those keys.
  `unnumbered_rows` records absent level labels. An absent number does not
  establish an extra independent level. A shared or ambiguous release link
  retains one published row. Physical coverage counts independently separated
  components. A single archive region can supply several components.
- `registered_sections` includes development where available.
  `outer_sections` requires matching A, B and C baseline map records from
  the frozen leave-one-donor-out roster. Every test donor is absent from all
  training and validation roles in its fold. Every section of that donor is
  assigned to that same fold. This verifies the historical map roster. The
  release selected no deployable predictor.
- All columns from `outer_sections` through the tissue, depth and field
  measures use held-out sections only. An empty fraction, registration error
  or depth indicates missing support. A zero area denotes absent held-out
  coverage. Technical registration is a local landmark check. It cannot clear
  final tissue QC. The supported fraction divides summed registered provisional
  dermis by summed provisional dermis. The field depth statistic is the median
  of median distances to the epithelial proxy across all eligible primary
  sampling windows. This pools windows and describes sampling geometry only.
- Across all 20 held-out sections there are 79.333 mm² of registered
  provisional dermis. The separate [assignment exercise](GEOMETRY.md)
  intersects additional masks, leaving 78.565 mm² before geometric exclusions
  and 58.691 mm² assigned. Never substitute these areas for each other.
- The two donors with held-out L and W share a run, slide, scan, panel,
  software version, preservation and donor-excluded fold **within** each
  pair. Both W observations come from one scan. The metadata cannot isolate
  tissue handling, batch and time effects or establish exchangeable QC.
  Shared-scan and shared-region indicators describe overlap with the technical
  study in each donor-excluded fold. The numerical registration checks have
  no manual landmarks.
- The [panel table](../results/biology/direction1/panels.tsv) checks gene design
  and measured flags only. The 23 paired regions use hAtlas_v1.1, with PECAM1,
  CDH5, CLDN5 and CCL19 present. The other two designs had a single representative
  file checked each. hSkin_v1 lacks PECAM1. Presence in a design cannot
  establish cellular expression or an independently validated cell type.
  The class counts in the JSON enumerate dictionary entries only.

## Reproduction and privacy

From the repository root on HPC3, with the signed Stage I inputs available,
run the following CPU jobs in sequence.

```bash
sbatch --parsable --wait --time=00:15:00 visual_review/review.sbatch -m biology.cohort
sbatch --parsable --wait visual_review/review.sbatch -m pytest -p no:cacheprovider -q biology/tests/test_cohort.py
```

[`cohort.py`](cohort.py) verifies the frozen Stage II plan, the Stage I release
chain through step 07, the original metadata and registration manifests, and
the step 03 sampling frame. The report includes public source hashes in
`sources`, source metadata hashes in `metadata_sources`, and five TSV hashes
in `outputs`. The public tables include only original candidate IDs for
donor-specific results. They omit source bundle identifiers, section IDs,
biopsy keys, cell and field identifiers, coordinates, and linkage tables.
Keep the original records restricted. No new acquisition is needed for this audit.
