# VesselBiology · Stage II

[Open the offline report](reports/index.html) in a desktop browser. Each tab presents one finding with an interactive figure, statistical context and a biological interpretation. The [overview](reports/index.html#overview) explains what the two studies can establish. Keep this repository, its reports, tissue images and downloaded tables on authorized systems.

**Human skin.** [Mural ADRA2B](reports/index.html#steele) · [Cells near the wall](reports/index.html#steele-walls) · [Width and T-cell density](reports/index.html#steele-width) · [T-cell residency markers](reports/index.html#steele-residency) · [CDH23 in veins](reports/index.html#steele-veins)

Mural cell labels showed 4.93-fold enrichment of ADRA2B RNA in 15 atlas donors and 5.05-fold enrichment in an independent cohort of 10 systemic sclerosis donors. The other four tested signatures did not pass the five-test correction in both cohorts. T cells and F3 fibroblasts were more common close to mapped walls in the atlas. The report separates these analyses by donor set, cell definition and measurement method. The prespecified patient questions about immune concentration and paired treatment remain untested.

**Mouse melanoma.** [Small wall profiles](reports/index.html#mouse) · [Division and distance](reports/index.html#mouse-biology) · [Mural neighbors](reports/index.html#mouse-mural) · [Endothelial Aplnr](reports/index.html#mouse-endothelium) · [Rhoj in tumor-like cells](reports/index.html#mouse-rna)

The two sections are unmatched. In [32 pairs of tumor-rich patches](reports/index.html#mouse-geometry) matched on [six features](reports/index.html#mouse-matching), mean profile density was 82.3 per mm² in sensitive patches and 144.4 in resistant patches. The resistant patch had the higher density in 23 pairs. Profiles supported by one to three cells accounted for the gap. With at least four supporting cells the means were 16.4 and 13.4 per mm², respectively. Select a point to inspect both patches, their matching features and the wall overlays in the [tissue viewer](reports/index.html#mouse-maps).

In the separate [division analysis](reports/index.html#mu-definitions), the original YUMMER workflow identified tumor-like cells from Xenium RNA counts. Of these, 29.5% in the sensitive section and 57.8% in the resistant section met a second rule for cell-cycle RNA. The report shows both 12-gene panels, thresholds and cell counts. There is one post-treatment section per response label. Fields, cells and spatial resamples describe within-section variation. Independent animals and verified treatment metadata are needed to evaluate resistance mechanisms.

## Study records

| Study | Code and plan | Recorded outputs |
| --- | --- | --- |
| Cohort and measurement checks | [biology](biology/), [fixed plan](configs/biology.yaml), [qualification](results/decision.json) | [Decisions](results/biology/), [status at the original release](runs/biology/status.md) |
| Human atlas and replication | [stage2_review](stage2_review/), [phase2_design](phase2_design/), [vascular](vascular/) | [Tests](results/stage2_review/), [feasibility](results/phase2_design/), [screen](results/vascular/) |
| Method A neighborhoods | [discovery](discovery/) | [Spatial analyses](results/discovery/) |
| Morphology H and replication checks | [vessel_biology](vessel_biology/), [vessel_ensembles](vessel_ensembles/) | [Neighborhoods](outputs/vessel_biology/), [replication](outputs/vessel_ensembles/) |
| In-house mouse study | [yummer](yummer/), [gtpase_skin_tumor](gtpase_skin_tumor/) | [Recovered tables](results/yummer_archive/), [cross-study checks](results/gtpase_skin_tumor/) |

The [import audit](provenance/README.md) and [source revisions](provenance/sources.json) identify the original ArborST trees. The main branch supplied the human studies and eligibility decisions. The uci branch supplied the YUMMER analysis and the tumor and skin reconciliation. Subsequent human studies retain their own cohorts and protocols. The [archive](archive/) preserves earlier report components and receipts. Prior HTML editions are linked from [Sources](reports/index.html#sources). Some of their links and historical run commands depend on the original checkout. The new report has its own verified links and receipts.

## Reproduce the report and checks

The report uses the recorded outputs, NumPy, Pillow and Python 3.11 or later. Firefox is required to publish a newly verified local edition. The existing Python 3.13 environment on simons-1 includes the extra analysis and test dependencies. From this repository run

```bash
PY="$HOME/disk/git/ArborST/runs/cache/vascular/env/bin/python"
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XENIUM_DATA="$PWD/data/raw/yummer"  # For the archived panel test only
"$PY" -B reporting/build.py
"$PY" -B reporting/build.py --check --screenshots
"$PY" -B scripts/check_preview.py --write
"$PY" -B provenance/verify.py --origin ../ArborST
"$PY" -B reporting/recover_mouse.py --check-cache
"$PY" -B -m reporting.matched
"$PY" -B -m stage2_review.lock --check
"$PY" -B -m pytest -q -p no:cacheprovider -rs
```

The [verification guide](reporting/README.md) explains the browser audit and offline build. Without private data, use `python -B reporting/build.py --check` and `python -B reporting/recover_mouse.py`. The latter checks 135 exports embedded in the original [YUMMER release](reports/yummer.html) and 30 matching tables. Its optional cache check reconstructs the 593 image fields from the private 1 µm maps. All 593 fields now have matching DAPI and wall detail at 1 µm. The [restricted display assets](results/yummer_qc/fields.json) contain 16 intensity levels and only pixels inside tissue support. To restore missing display layers from the original private maps use `python -B reporting/recover_mouse.py --write-views`. The checker independently replays all fields and compares the ten original high-resolution examples pixel by pixel.

## Data access and historical reproduction

The private HPC3 checkout at `~/pub/git/ArborST` supplied analysis caches, manifests, available human data and original mouse geometry results. They live outside Git under `runs/cache`, `data/raw`, `manifests` and `results/yummer`. The report uses the archived study results. It does not require reprocessing the original Xenium runs. The local `data/raw/yummer` input contains the feature list for panel verification. Handling raw data requires the corresponding authorized storage and study environment.

The original `uv.lock` is a checksum-pinned historical input. Its matching project settings live in [archive/uci/pyproject.toml](archive/uci/pyproject.toml). Keep that lock intact during verification.

The small support packages for the original geometry, measurement and eligibility checks retain their historical interfaces. Use [ArborST](../ArborST/README.md) for method development. For raw H remapping, add the sibling ArborST checkout last on PYTHONPATH in a compatible PyTorch environment, restore its weights and check the external paths in [inputs](vessel_biology/inputs.py) and [data](vessel_biology/data.py). Use an isolated copy for new analyses. The archived run ledger, checksum inventory and original report receipts refer to their original layouts.

Keep the clinical qualification criteria fixed. Never use an exploratory association, a technical control or simulated data to authorize a patient estimate.
