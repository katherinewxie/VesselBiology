# Cdc42 family expression in mouse skin and YUMMER melanoma

Open the [focused study](../../reports/yummer.html#gt) or the [same chapter in the investigator report](../../reports/index.html#gt) on an authorized computer. Tables, searches, maps and Plotly figures are embedded. For the interactive gene browsers and downloads use a current browser with JavaScript and native DEFLATE support. Follow the [viewing guide](../../reporting/README.md) for loopback access. These files contain private summaries from two mouse sections. Keep both HTML editions, raw measurements, derived tables, caches and screenshots inside the authorized workspace.

## Scope

[The initial plan](plan.json) describes an exploratory analysis. Section labels and earlier results were already known. Each response group contains one treated FFPE section. The precise drug, timing, mouse identities and criterion for resistance remain unknown. No RNA-based assignment of the regimen, anatomical vessel identity, oxygenation, GTP loading, treatment efficacy or patient estimates is possible here.

The supplied H5AD is an integrated murine skin atlas. [Source reconciliation](provenance.py) independently identifies the 16 libraries in five published studies and checks the count layer at every retained cell and feature. These are 10x Chromium 3′ data. No Parse Biosciences library or paired skin and melanoma sample is identified. The original studies include spliced counts, dermal and sorted cells, pools and distinct ages. See the embedded origin table before comparing samples. Use the published linked articles and GEO series in the report to interpret the populations.

[Early changes](skin.py) compare libraries only within their own studies. The matched analyses weight overlapping groups by the harmonic mean of their RNA mass. The estimator, diagnostics and all negative results remain separate from the earlier vessel studies. Cdc42, Rhoj and Rhoq are distinct targets. Rhoq has no Xenium feature. Continue to treat a missing probe differently from zero molecules in a measured gene.

## Reproduce the private run

Use the existing project environment on HPC3. Work from the repository root with a private umask. Set `YUMMER_ROOT` to the authorized unmodified Xenium run directory including its workbook, and `SKIN_H5AD` to the exact atlas file `integratedskindata_corrected_harmony.h5ad`. Keep the original files read-only. No path to either file is needed by someone opening the finished report.

1. Reproduce the [whole-section analysis](../README.md) and [tumor-rich masks](../tumor/README.md) through their verification stages. Reuse intact prior receipts when available.
2. If these downstream inputs are missing, run `YUMMER_ANALYSIS_ONLY=1 bash yummer/response/run.sh` followed by `YUMMER_ANALYSIS_ONLY=1 bash yummer/perivascular/run.sh --full`. These commands stop at the validated inputs so the downstream study can run before building HTML.
3. Run the commands below. For a fresh cache, enable the separate 20-library public download array. The remaining data readers fetch their public inputs as needed. Reuse the stored source files and checksums for a replay. This work uses CPU nodes in the XHX_LAB account. The batch scripts load the cluster Miniconda module. The paired study loads R/4.5.2 to read the published Seurat object. No GPU is needed.

```bash
umask 077
export YUMMER_ROOT SKIN_H5AD
test -d "$YUMMER_ROOT" && test -s "$SKIN_H5AD"
GTPASE_FETCH=1 bash yummer/gtpase/run.sh --full
python3 -B reporting/check_links.py
```

The [workflow](run.sh) submits dependency-linked CPU jobs with bounded arrays and waits for final checks. Use `--core` for the first set of analyses and `--finish` to validate those receipts, repeat the follow-ups and build both HTML editions. Individual jobs use `yummer/run.sbatch yummer.gtpase.launch MODULE`, with indices defined by the workflow. A successful launcher checks the expected stage name, source digest and job identifier. Preserve failure logs in `runs/cache/yummer/logs/`. The completed workflow writes private summaries under `results/yummer/gtpase/` and restricted caches under `runs/cache/yummer/gtpase/`.

### Compare a fresh analysis with a previous run

Use a separate private working tree with the same upstream results and the unmodified source inputs. For this check start without `results/yummer/gtpase/` or any computed files in `runs/cache/yummer/gtpase/`. Cached public downloads may be reused after verifying their checksums. Set `FIRST_RESULTS` to the first run’s archived `results/yummer/gtpase` directory. Use the same `SKIN_H5AD` and `YUMMER_ROOT` values in both workspaces.

```bash
YUMMER_ANALYSIS_ONLY=1 bash yummer/gtpase/run.sh --full
source scripts/env.sh
python -B -m yummer.gtpase.compare_runs "$FIRST_RESULTS" results/yummer/gtpase
```

`YUMMER_ANALYSIS_ONLY=1` stops the repeat after verification, leaving the released HTML untouched. The [comparison](compare_runs.py) recomputes every table and stage receipt digest and checks the list of stages, disjoint job IDs, original atlas and section fingerprints, numerical summary, and hashes for the three display files. It requires byte-identical TSVs. Each run must first pass its own verification against its sources. A computational repeat tests reproducibility of the code and adds no new animals.

## Designs and interpretation

| Question | Inputs and methods | What limits the conclusion |
| --- | --- | --- |
| What changed in each wound? | [Atlas counts](intake.py), [source checks](provenance.py), [papilla markers](papilla.py), [label transfer](atlas_model.py) and [independent day 4 plan](validation.json) | Unpaired libraries, pooled wounds, sample selection and age. The first papilla signal failed in independent animals. |
| What accompanies the targets in fibroblasts? | [Independent marker panels](compartment_plan.json), [relative abundance](balance_plan.json), [overlap](fibroblast.py), [sorted](sorted_plan.json) and [paired](paired_plan.json) tests | The two later checks of Rhoq relative to Cdc42 did not meet their criteria. [All three ratios](synthesis_plan.json) were compared after seeing those data. |
| Does the lower Rhoj signal arise in tumor-like cells? | [Molecule recount](native.py), [assignment](spatial.py), [distance](nearness.py), [profile definitions](profiles.py), [all 5,006 genes](panel_map.py) and [metabolic regions](regional_plan.json) | Spatial block resampling here conditions on two fixed sections. Inferred wall profiles and cell labels cannot establish flow or lineage. |
| Does the tumor pattern generalize? | [Culture and clone comparisons](systems_plan.json), [checkpoint cohorts](response_plan.json), [marker sensitivities](projection_plan.json) and [serial samples](serial_plan.json) | Different treatments, models, time points, cell mixtures and expression scales. A failed primary test remains a failure. |
| Which wound programs transfer? | [Selection and external testing](repair_plan.json) with [local tumor and myeloid checks](micro_plan.json) | Selected individual genes had better agreement than whole programs. The three-gene myeloid contrast was chosen after inspection. |
| Does the exploratory fibroblast ratio recur elsewhere? | [Independent regional plan](geography_plan.json) and [regional analysis](geography.py) on GSE178758 and GSE151850 | Both sorted day 7 regions go the other way. Whole-skin measurements address tissue mixture. Sorted replicates are very similar and may not be independent. |
| Is myeloid RNA consistent with the same biology? | [Treated YUMMER pools](multiplex_plan.json) and [marker contrasts](myeloid_plan.json) across 26 units | GSE306115 provides two pools and five HTO features, with only four declared tags. Pre-tag quality control retains 7,319 cells. The study reports 1,671 cells after filtering and tag processing. A separate six-tumor study links Rhoj to cells carrying matrix or tumor markers. |
| Could Ccr2 explain the drop in the three wound genes? | [Marker mixture plan](myeloid_mix_plan.json) and [decomposition](myeloid_mix.py) | Both Ccr2 groups lose much of the combined RNA signal. The share term contributes 0.8% of the total drop. Marker detection is an incomplete account of population structure. |
| Does DLL4 inhibition consistently lower endothelial Rhoq? | [Test plan](notch_plan.json), [mouse organ and single-cell comparisons](notch.py), [nuclear readback](notch_nuclei.py) | The liver criterion failed. In both tumor-like and endothelial cells of R, Notch4 is higher and Hes1 is lower. The four-gene sum in tumor-like cells depends on Hes1. Local Rhoq remains unmeasured. |
| Are the two fibroblast associations distinct? | [Direct comparison in six tumor libraries](stroma_plan.json), [library effects](stroma.py) and [spatial checks](stroma_local_plan.json) | Four of six tumor contrasts agree. The single planned transfer test failed. Specific stromal chemokine RNAs are higher in R, with most regional Ccl2 and Ccl7 molecules in tumor-like cells. |

[The fibroblast analysis](../../reports/yummer.html#gt-stroma) matches on background RNA depth in each of the original 16 libraries, 20 additional skin samples and six YUMMER tumors. It keeps unsupported comparisons visible. [The tumor extraction](stroma_cells.py) checks every GTPase against the earlier gene counts. [A separate readback](stroma_native.py) checks all 13 spatial features against nuclear and Q30 interior totals, then [the spatial analysis](stroma_local.py) computes source shares and post hoc sensitivity checks. The seven-gene chemokine-related group includes Ptgs2, which is distinct from the Ccl genes. The fibroblast and stromal definitions differ. Neither a program score nor Cdc42ep4 can recover unmeasured Rhoq in the sections.

The [DLL4 input hashes](notch_sources.json) pin the two additional mouse studies. The [SRA crosswalk](notch_mapping.json) links all 30 GSE231612 count columns through the original file names to their sample treatment records. The loader checks the assignments, including the two liver arms listed in a different order in the series description. [The 16 pooled GSE110501 profiles](notch_cells.py) use mouse host reads, independent counts in each pool and three endothelial selection rules. The [HTML comparison](../../reports/yummer.html#gt-notch) presents those results alongside GSE319704 and the two local sections. Only the liver sign check was designated as primary in this follow-up. Omitting each downstream transcript in turn was a post hoc sensitivity analysis.

[Source checksums for the region challenge](geography_sources.json) and [the pooled tumor study](multiplex_sources.json) identify each input to the follow-up analyses. The [tag assignments](multiplex.py) sum the entire RNA library independently of antibody counts. The [depth analysis](myeloid_context.py) uses a smaller denominator after removing tested markers and genes. It compares cells within libraries. The [spatial decomposition](myeloid_mix.py) instead uses the full matched assignment denominator. Repeated observations within an animal, pool or spatial block are never counted as new mice.

Log changes refer to differences in mean log expression per independent unit. Log ratios refer to differences in mean log ratios within that unit. The six-study analysis averages study changes equally, preserving the sex or matched blocks within each study. Its joint tail tests the null within the selected studies. A separate sign test uses study directions alone. Multiple-testing corrections apply to their named families only. No claim of public preregistration or external confirmation follows from selecting a new contrast.

### Tumor states and cell-cycle markers

The [within-cell analysis](../../reports/yummer.html#gt-within) separates spatial patterns, correlations inside dissociated samples and two reporter-sorted states of a cultured line. The [metabolic comparison](metabolic_plan.json) was chosen after the original YUMMER measurements. It fixes one prediction and six secondary tests before inspecting the expression associations in [GSE279468](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279468). This ordering is documented locally. The [SRA identities and hashes](metabolic_sources.json) link original filenames to each accession. The processed matrix named “transplanted” also includes primary tumors. The [reader](metabolic.py) distinguishes the two, reports excluded primaries and uses equal weight per primary tumor. It keeps the processed expression on its supplied scale.

The [follow-up plan](cycle_plan.json) covers controls prompted by the secondary results. The [per-library analysis](cycle_cells.py) compares detection with 99 other genes matched on detection frequency. The [analysis of mixture and cell state](cycle.py) checks the same association in skin, separates changes in marker frequencies from changes in local RNA rates and checks the interpretation with [GSE174520](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174520). The latter is a human cell line. The [annotation versions and data hashes](cycle_sources.json) distinguish the transcript-level inputs from the summed gene values. Quiescent and cycling profiles from that line provide a descriptive comparison. No human clinical outcome is evaluated. The comparison against 200 genes of similar expression was added after the reporter results.

The [matched detection comparison](../../reports/yummer.html#gt-rates) estimates differences in percentage points using common support. The [analysis](synthesis_rates.py) follows the [post hoc effect-size specification](rates_plan.json). Detection percent is standardized over bins within each library, then the eligible libraries receive equal weight. The raw, matched and alternative estimates share one table. The bin counts permit an independent reconstruction of the contrast and effective sample sizes. This question differs from the spatial decomposition, which retains the one-marker group and uses RNA weights.

## Verification

[Analysis verification](verify.py) rechecks the original atlas and spatial inputs, stage hashes, aggregate counts, marker and target assignments, design sizes, test statistics and multiple-testing families. It independently recomputes opposite-half rank correlations from field counts. A changed source, stale cache, extra unsigned table or a narrative anchor that no longer matches stops generation. The [report generator](../../reporting/gtpase.py) loads only verified records.

To rebuild after changing the HTML or its generator with intact analysis results, run the commands below. The first command opens both candidates in offline Firefox at desktop and phone widths. The [readback](check_page.py) independently reconstructs all count planes, compares every embedded table and chart input with source measurements, and checks the report and screenshot digests at both widths. Inspect the screenshots in `runs/cache/illustrated/browser/`, including the `yummer/` subdirectory. The additional receipt is `runs/illustrated/gtpase.json`. A quick build lacks the required screenshot evidence.

```bash
sbatch --parsable --wait --account=XHX_LAB --job-name=gt-report --time=01:30:00 --mem=24G --cpus-per-task=6 --export=ALL,ARBOR_SCREEN_WORKERS=4 visual_review/review.sbatch reporting/build.py
sbatch --parsable --wait --account=XHX_LAB --job-name=gt-readback --mem=16G visual_review/review.sbatch -m yummer.gtpase.check_page
python3 -B reporting/check_links.py
```
