# Vessel ensembles

Is each skin vessel its own inflammatory unit? An exploratory Stage II study on the walls drawn by Method H. The report is `reports/vessel_ensembles.html`.

[Plan](PLAN.md), frozen before any result. [Claims](CLAIMS.md), frozen after the atlas and before replication.

## Run

```bash
export PYTHONPATH=$PWD:$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=runs/cache/vascular/env/bin/python; E="$PY -m vessel_ensembles"   # in zsh use ${=E}
```

| Step | Command |
|---|---|
| Tests | `$PY -m pytest vessel_ensembles/tests` |
| Planned questions E1 to E3 | `$E.private atlas <variant>`, then `$E.summary atlas <variant>`. Variants: main, any_subtype, apart30, yield100, deep, centers, rna |
| Planned question E4 and genes beside arteries and veins | `$E.av atlas` |
| Remaining planned screens | `$E.planned gaps`, `$E.planned lesion` |
| Leads | `$E.fibro atlas`, `$E.modules atlas`, `$E.field atlas`, `$E.reach atlas`, `$E.kind atlas`, `$E.muscular atlas` |
| Claims, and attempts to break them | `$E.claims atlas <variant>`, `$E.rivals atlas` |
| Checksums | `$E.freeze check plan`, `$E.freeze check claims` |
| Scleroderma | `$E.claims ssc` |
| Fresh cohort GSE347614 | `$E.fresh download`, `unpack`, `prepare`, `maps` (GPU, `/srv/disk01/xhx/envs/frid/bin/python`), `measure`, then `$E.audit`. `vessel_ensembles/fresh.sh <gpu>` runs all of these. Judgements go to `judgements.tsv`, then `$E.audit score` |
| Checks made after the freeze | `$E.report.rules`, `$E.report.cells_only` |
| Report | `$E.report.tissue`, `$PY -B reporting/ensembles_page.py`, `$PY -B reporting/build.py` |

Each step takes one to two minutes on 6 to 8 cores, except the download (29 GB) and the maps. Tables per donor and region stay in `runs/cache/vessel_ensembles`, which is not in Git. The inputs are the tables of [`vessel_biology`](../vessel_biology/README.md).

## Outcome

No claim is replicated. GSE347614 failed its audit (101 of 200 outlines supported, 80% needed), so it is technically inconclusive and **`claims scle` was not run**. Its gene results are unseen. Do not run that command without a new frozen plan, because the cohort can be opened only once.

The audit rule (two endothelial cells or more) was written in `audit.py` after the claims were frozen and before any picture was seen. With one cell, up to 187 of 200 would pass.

## Files

| File | Role |
|---|---|
| `pairs.py` | Shared variation of cell pairs, free of counting noise |
| `load.py` | Cells, outlines and counts of one region |
| `claims.py` | The three claims as fixed tests |
| `rivals.py` | Shared RNA, lymphatic vessels, valves, arteries, chance |
| `fresh.py`, `audit.py` | File handling and blinded pictures of the fresh cohort |
| `report/` | Work done after the freeze, for the report |

Results are in `outputs/vessel_ensembles/<cohort>/`. Every file with donors lists them under `by_donor`.
