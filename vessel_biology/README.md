# Vessel biology from drawn walls (Stage II)

Which cells and programs sit beside blood vessels in skin, measured from Method H walls. The [report](../reports/vessel_biology.html) has the results. Everything here is exploratory.

| Step | Command |
|---|---|
| Plan | [PLAN.md](PLAN.md), then amendments [1](AMENDMENT1.md), [2](AMENDMENT2.md), [3](AMENDMENT3.md), [4](AMENDMENT4.md) |
| Maps and planned questions in the atlas | `vessel_biology/run.sh <gpus>` |
| Checks after the first results | `python -m vessel_biology.followup atlas`, `partners atlas`, `zones atlas rna_type`, `zones atlas`, `programs atlas` |
| Freeze, then open the second cohort | `python -m vessel_biology.freeze write discovery`, `vessel_biology/replicate.sh` |
| Both cohorts | `python -m vessel_biology.width`, `concord`, `width_centers`, `density`, `figures` |
| Report | `python -B reporting/vessel_page.py`, then `reporting/build.py` |

Use `runs/cache/vascular/env/bin/python` with `PYTHONPATH=$PWD:$PWD/src`. Only the maps need a GPU. Maps, tables and calls stay in `runs/cache/vessel_biology` and are not in Git.

`zones ssc` stops at mast cells because no gene is measured in enough donors there. `concord` computes the gradients of the second cohort instead.

**Third cohort.** Amendment 4 fixes the test for [Zenodo 20388043](https://zenodo.org/records/20388043). It is not downloaded: Zenodo refuses this server. No loader for it exists yet.
