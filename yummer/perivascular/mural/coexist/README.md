# Do stromal cells occupy profiles lacking mural RNA?

This [exploratory follow-up](plan.json) uses the previously verified [mural analysis](../README.md). Separate markers and spatial neighborhoods cannot establish conversion between cell types. [Pericyte–fibroblast transition in experimental models](https://pmc.ncbi.nlm.nih.gov/articles/PMC5035870/) motivates testing a spatial alternative without attributing a mechanism to either YUMMER section.

For every anchored multicell profile, ask whether it has a nearby mural-marker candidate and whether a **different** nearby cell carries stromal RNA. The primary stromal label excludes candidates with mural, tumor, immune or endothelial evidence. The broader label retains competing tumor and immune evidence. These gates are mutually exclusive at cell level. A profile can have both kinds of neighbors.

The output table records four exclusive profile counts. In `m_only` and `f_only`, the profile has only mural or only stromal candidates. The other outcomes are `both` and `neither`. `delta_pp` is the percentage with a stromal neighbor among mural-negative profiles, minus the corresponding percentage among mural-positive profiles. Profiles differ in how many eligible positions they have. For each radius, retain mural status, neighborhood, local RNA depth bins and eligibility for the stromal label. Restrict to potential stromal positions within the radius of the selected profiles. Estimate chance stromal positivity if the labels move among these positions within each depth and local field stratum. Subtract the expected percentage-point contrast to obtain `residual_pp`. The omission range drops one 800 µm block of profile anchors at a time with the original expected probabilities held fixed. Native segmentation adjacency has observed joint counts only.

The 10 µm comparison gives no consistent evidence for preferential occupation of mural-negative profiles by stromal candidates. The direction after conditioning depends on gate stringency and radius. Raw segmented edges in R also give a different contrast from the centroid analysis. Cross-sectional RNA does not distinguish cellular conversion from differences in tissue composition, local marker expression, detection or segmentation.

Run from the authorized checkout after [the parent verification](../verify.py).

```bash
set -eo pipefail
umask 077
mkdir -p runs/cache/yummer/perivascular/mural/coexist results/yummer/perivascular/mural/coexist
sbatch --parsable --wait --job-name=ym-muraljoint --output=runs/cache/yummer/perivascular/mural/coexist/%x-%A_%a.log yummer/run.sbatch yummer.perivascular.mural.coexist.run
```

The private directory `results/yummer/perivascular/mural/coexist` holds `joint.tsv` and `verification.json`. It has an independent verification receipt linked to the original measurement release.
