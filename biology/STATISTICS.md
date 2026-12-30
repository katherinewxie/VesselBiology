# Stage II statistical design and synthetic verification

The [frozen plan](../configs/biology.yaml) covers blood vessel profiles only. Its SHA-256 is
`8fd4de8e4451e544c5a1701c150a66f4103990e0c42c4c050ed011b14e02ee1b`.
The [release](../results/stage1_release.json) and [qualification record](../results/decision.json)
govern biological use. The original measurements remain unqualified. The modules here can
exercise the estimators with artificial inputs. They neither load study outcomes nor authorize
inference. Technical success cannot override pending independent reading, condition coverage,
donor exclusion, identity, registration, batch or tissue checks. Both questions remain open.

## Reproduce the engineering checks

Run the following commands in order at the repository root on HPC3 under the standard CPU
account defined in [review.sbatch](../visual_review/review.sbatch). Each job waits for its
predecessor. Stop if any job fails. The [HTML report](../reports/index.html) includes these
outputs alongside separate qualification evidence.

```sh
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim calibrate
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim validate
sbatch --parsable --wait visual_review/review.sbatch -m biology.sim_checks
sbatch --parsable --wait visual_review/review.sbatch -m pytest -p no:cacheprovider -q biology/tests
```

| Artifact | Intended use |
|---|---|
| [Calibration](../results/biology/synthetic/calibration.json) | Frozen minimum-count selection from a conditional null |
| [Validation](../results/biology/synthetic/validation.json) | Independent null and planted cohorts, synthetic geometry demonstration, diagnostics and contrasts |
| [Post-validation checks](../results/biology/synthetic/diagnostics.json) | Every null rank replayed with integer counts and a separate off-grid stress test |
| [Source and test files](tests/) | Known-answer and regression checks, including calibration replay and source hashes |

The CLI accepts no patient files. A synthetic record carries `synthetic_only=true` and
`patient_inference=false`. Source hashes and seeds travel with its results. Validation verifies
the calibration hash inputs and reproduces the full grid before generating alternative draws.
Diagnostics verify the validation inputs. A failed rerun may leave a previous file in place.
Check job status and the source digests of the record. Rebuild the [HTML report](../reporting/README.md)
and rerun browser verification when releasing new results.

## Estimands, statistical units and multiplicity

1. In a qualified baseline lesional AD cohort, estimate mean excess T-cell concentration,
   comparing observed H20 with its conditional expectation given immune geography.
2. In verified dupilumab pairs, estimate the median within-donor difference in T cells per
   millimetre of eligible outer wall at week 12 relative to baseline lesional tissue.

The two primary p-values share a Holm family at 5%. A missing endpoint retains its slot
with adjustment input 1 and appears as untested with a null p-value in outputs. Exploratory
composition, stromal and treatment analyses use separate Benjamini–Hochberg families, with
membership fixed in the YAML file and missing slots reserved. Sensitivities compare estimates
and intervals without additional test selection. Psoriasis is descriptive only.

A donor contributes once per contrast. The minimum is six eligible donors or complete pairs,
subject to the original Stage I requirements on strata and coverage. Keep nested levels
together for all 10,000 donor bootstrap draws and report 95% percentile intervals and every
delete-one estimate. Small donor samples limit precision. These intervals are conditional on
the frozen prediction pipeline and estimated section null means. They omit training uncertainty.
See [common statistics](stats.py).

## Spatial allocation and concentration

[Allocation](geometry.py) uses the physical nearest eligible exterior in a connected region of
viable registered dermis. Exclude vessel interiors, missing tissue and all a priori QC masks.
Censor territory nearest a truncated or overlapping profile. A lexical ID resolves distance
ties. Each eligible cell and pixel centre belongs to one profile. Bands have a strict lower and
inclusive upper edge at 0, 20, 40, 80 and 150 µm, plus the remaining distance beyond 150 µm.
The primary band is $(0,40]$ µm. Supported profiles require positive length and assigned area.

At each section rank all supported profiles by decreasing target count, including zeros.
For $m$ profiles and $n>0$ near-wall targets,

$$
H_{20}=\frac{\sum_{j=1}^{\lceil m/5\rceil} N_{(j)}}{n}.
$$

The tie-breaking order has no effect on the sum. A section with no targets has undefined
concentration. [The randomization code](stats_h20.py) recalculates the top sum on every draw.
At 20%, the ceiling rule can give more than a fifth of profiles. The 0–100% curve applies
the same ceiling at 5-point increments. Its null envelope is pointwise.

### Conditional null and controls

For the primary question exchange the T-cell label among immune cells. Condition on section,
connected tissue component, band, 500 µm square, 150 µm depth interval, appendage distance
below or above 50 µm, and within-section tertiles of local immune density. Estimate background
from profile annuli $(80,150]$ µm pooled within section, component, depth and appendage stratum.
Use a separate bin for unavailable background and repeat on profiles with measured background.
Both location and immune status are fixed in the primary null. Each stratum's T-cell total
is fixed. Multivariate hypergeometric sampling of the profile counts is equivalent to uniform
individual label shuffling without replacement.

The broad immune control exchanges immune labels among all eligible cells, dropping the
immune-density stratifier. Dendritic labels can be exchanged among immune cells. For the block
control, permute intact label vectors between equal-size packets of at least two cells from
50 µm microblocks within each matching stratum. Sort coordinates by local y and x within each
packet. This preserves packet vectors and coarse tissue boundaries. Fine-scale distances within
differently shaped packets may change.

Count a cell as movable if its stratum permits a label and owner change. For packet shuffles the
corresponding vector position must vary in both owner and label. Require at least eight such
cells and at least 20% of eligible cells. Report immobile strata and exclude uninformative
sections. Distinct cells within a stratum must be exchangeable under the specified null.
Unmeasured tissue gradients or local immune clusters may violate this assumption. Poor block
support limits the strength of a composition result even if the independent-cell null is informative.

For each synchronized draw average sections within biopsy, biopsies within donor, then donors
equally. Let $G$ be the observed group mean and $G_b$ its value at draw $b$. Report
$G-\overline{G_b}$ and the tie-inclusive upper-tail probability
$(1+\sum_b \mathbf{1}[G_b\ge G])/(B+1)$ with $B=9{,}999$.
Paired lesional minus non-lesional and week-12 minus non-lesional excesses use the
within-donor difference and exact sign test.

### Stromal and segment analyses

[The count model](stats_count.py) analyzes all supported profiles with measured denominators
and complete covariates. Verify fibroblast identity independently of the marker and niche
labels. At least one Q20 CCL19 molecule defines positivity in a fibroblast. A measured zero
positive count with a positive fibroblast denominator is valid. If there are no fibroblasts
the fraction is undefined. An absent gene or unverified identity precludes this analysis.

The NB2 profile count model uses $A_v$ in mm² of the assigned band. If $f_v$ is the
fibroblast-positive fraction and $q$ its pooled profile interquartile range,

$$
\log \mu_v=\log A_v+b_{\text{section}(v)}
  +\beta(f_v-\mathrm{median}(f))/q+X_v\gamma,
\qquad \mathrm{Var}(N_v)=\mu_v+\alpha\mu_v^2.
$$

Fixed nested section intercepts absorb donor and biopsy intercepts. The controls are
log-one-plus total fibroblast density, depth, log caliber, subtype indicators,
log-one-plus matched background T-cell density and appendage distance. Numeric controls
are standardized. Report $\exp(\beta)$ per IQR and refit after removing each donor with
the same full-sample IQR. Use the delete-one jackknife standard error on the log scale and
a t reference with donor count minus one degrees of freedom. The Pearson dispersion and
within-section row-standardized four-nearest-neighbor residual Moran statistics are descriptive
fit checks. Small sections use all available neighbors up to four. Residual dependence merits
review even with donor-based intervals.

Check convergence, positive IQR, observations per coefficient, full rank, design condition
number, overdispersion and all delete-one refits. Caliber needs its own qualification.
When the full model is unavailable or unstable, the simpler comparison pools T-cell
counts and areas separately above versus at or below each section's median fraction.
Estimate the signed difference in rates per mm² using the section–biopsy–donor hierarchy.
Only one stromal model occupies the planned testing slot. The fallback is unadjusted and
answers a narrower question. A corresponding venular-minus-capillary contrast compares subtypes.

Independently qualified complete single-ring profiles permit the [arc analysis](geometry_arcs.py).
Normalize T and CCL19-positive fibroblast counts by the band area assigned to each equal-length arc.
Exclude truncated rings, missing areas and constant vectors. Correlate the two densities within
each profile, average profiles within section, then use the same hierarchical mean and
upper-tail test with independent random circular shifts of the stromal vector. The synthetic
example uses eight arcs. Interpretation requires approximate rotational exchangeability.

## Paired burden decomposition

[The paired implementation](stats_paired.py) accepts one row per screened section with unique
section, donor, biopsy, condition, fold and level order, verified therapy, site, time, tissue,
batch and fold flags. Clinical input must come from the external evidence gate. Candidate
membership alone is insufficient. BK27 remains in the other-therapy group. Report excluded
sections and enumerate missing conditions per contrast. Non-lesional baseline is optional
for the primary before–after comparison. Disallow fold changes within donor and conditions
outside the prespecified three.

Sum eligible extravascular area $A$ in mm², supported wall length $L$ in mm and unique
near-wall T-cell count $N$ over levels within biopsy and then biopsies per donor-condition.
Use the same support throughout. Check $N/A=(L/A)(N/L)$ after pooling. A zero $A$
precludes analysis. A zero $L$ leaves wall-normalized rates unavailable and is flagged.
Retain true zero counts in absolute changes. The residual CCL19-positive fibroblast density uses
assigned near-band area.

For week 12 minus lesion, lesion minus non-lesion and week 12 minus non-lesion, give the median
paired change and delete-one estimates. The two-sided exact sign test uses donor signs conditional
on non-ties, reports ties at tolerance $10^{-12}$, and assigns p = 1 for all ties in an otherwise
sufficient sample. Restrict logs to positive pairs. Verify

$$
\Delta \log(N/A)=\Delta\log(L/A)+\Delta\log(N/L).
$$

Compare $\Delta\log(N/L)-\Delta\log(L/A)$ directly within donors. Also compare absolute
magnitudes in the same order. The offset sensitivity conditions on the pair's total count.
Given positive lengths, the week-12 binomial probability uses the log length ratio as its
offset. The conditional Poisson rate ratio thus removes donor intercepts. Report all-zero
or separated pairs and unstable refits without adding pseudocounts.

Repeat with 20 and 80 µm bands, the first eligible prespecified level per biopsy, ±1 µm radial
changes, a 2 µm registration translation and differing or matched valid widths. Bias scenarios
assume week-12 observed length equals true length times $(1+e)$ relative to baseline.
For the hypothetical band displacement $d$, replace $N$ by $N-dN_{80}$ truncated to
$[0,N_{80}]$, where $N_{80}$ counts T cells out to 80 µm. The grid uses
$e\in\{-0.10,0,0.10\}$ and $d\in\{-0.04,0,0.04\}$. These are stress tests. Actual
between-condition measurement bias must be checked externally before interpreting change.
No contrast identifies causal drug effects, recovery rates or the persistence of individual vessels.

## Separate synthetic exercises

[Calibration and repeated validation](sim.py) use disjoint random streams. For each
calibration grid point, generate 32 fixed sets of profile capacities. Two spatial
strata each contain 120 immune cells assigned with independent lognormal profile weights
(log-scale standard deviation 0.32). Split targets as equally as possible between strata.
Generate 2,048 conditional draws on each support. Average the mean H20, saturation frequency
and 90th-minus-10th percentile span over supports. Require at least two ranked profiles,
mean at most 0.50, saturation at most 0.01 and span at most 0.25. Require every grid pair
at least as large along both axes to pass. Minimize the sum of ordinal grid indices with ties
resolved first by T count then by profile count. This selected **10 profiles and 30 T cells**
from 1,966,080 conditional draws. These are simulation-based eligibility cutoffs.
They do not guarantee adequate support for every off-grid combination.

In 1,000 new synthetic cohorts, each H20 test uses eight equally weighted donors, each
with 20 profiles, 45 T cells among 240 immune cells, and 999 null draws. The first of
1,000 exchangeable simulated draws supplies the null observation. The injected alternative
gives cells in a random fifth of profiles triple selection weight, sampling without
replacement at fixed stratum totals. Independent nine-pair sign tests use normal differences
with standard deviation one and mean zero or −1.2. Report raw and Holm rejection frequencies
and exact binomial 95% intervals. These frequencies describe the chosen artificial mechanisms.
The actual donor design, spatial clustering and tissue errors may behave differently.

[The geometric demonstration](sim_demo.py) has 31 sections across 27 biopsies for nine
synthetic donors, generated on a 750 µm square with 25 polygonal profiles and 8,000 candidate
sites. A 2.5 µm grid supplies area quadrature. The examples share site coordinates and geometry
templates. Each section has its own stream for focal assignments, synthetic cell identities
and marker counts. The T-cell probabilities also share a donor-specific multiplier. A missed
non-lesional observation and an all-zero week-12 count
exercise the exclusion rules. The special `SYN-` identifiers, artificial counts, common
templates and planted associations must stay segregated from real outcomes. The block
control kept only one synthetic donor, so its p-value is unavailable.

[The post-validation diagnostic](sim_checks.py) holds the frozen design fixed. Within each
exchangeable null cohort compute integer sums of top counts across donors. Assign each
possible observation the number of entries at least as large, divided by 1,000. The fraction
of these probabilities at or below the test threshold is the conditional attainable size.
Combine independent cohort probabilities with a Poisson-binomial distribution. Derive the
sign-test size by enumerating all possible sign counts. An additional independent sensitivity
checks profile counts around and beyond the calibration grid at the selected T threshold.
Neither calculation revises the threshold or the observed rejection rates.

### Interpretation of the synthetic release

At a raw 5% cutoff, H20 rejected 34 of 1,000 null cohorts. Replaying all tied ranks gave
an attainable size of 4.1852% and a central 95% range of 30–55 rejections. The actual count
falls inside that range. The sign test rejected 49 null cohorts. Its exact size with nine
continuous symmetric differences is $20/512$, or 3.90625%. The two tests together rejected
at least once in 23 null cohorts after Holm adjustment. After correction the planted H20
and paired signals were detected in 889 and 676 cohorts respectively.

With only 30 targets, the later stress test exceeded the 50% mean-share limit at 21 and
22 profiles, despite both counts falling between calibration grid points. At 100 profiles
the null mean was about 80%. Rounding and sparsity can create high apparent concentration.
The absolute H20 percentage on its own offers little evidence of a localized signal.
Inspect the matched null, exchangeability, roster and measurement support together.
