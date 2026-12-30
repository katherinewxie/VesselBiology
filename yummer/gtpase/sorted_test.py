"""Independent two-series check of the one preselected fibroblast RNA ratio."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha

from .base import HERE, TARGETS, finish, tab
from .public_files import DIRECTORY, fetch, field, samples

PLAN = HERE / "sorted_plan.json"
PLAN_SHA = "ee5e7b59cd50b035b74f091eb7fcff91d55901edd5d0d260a5f798bf8bf5d1bf"
STUDIES = ["GSE278333", "GSE134789"]
FILES = [
    "GSE278333_Shook_Bulk_RNA_Seq_12_sample_featureCounts.txt.gz",
    "GSE134789_5dwNS_fibroblasts_genesymbol_RPKM.txt.gz",
]
PINS = {
    "GSE134789_family.soft.gz": "cd3b1a6dcd8e8c1ed21a04d0cb6b5784baf5e2aa8e5487ef64bdc1d568e1b914",
    FILES[1]: "34e935890bbe953a7e71ec33cf29edb67a14c38f16495954ad3152584b73d7f9",
    "GSE278333_family.soft.gz": "9689b948fe1da60e2ca35abbd0de2e844192e170f4b52f5b2e1e046b935aaa9a",
    FILES[0]: "6303dec6a6e852748ebd7fe5ca46b265419aba623bb312c839f13bdb9731ca59",
}
CONTROLS = ["Hprt", "Ppia", "Tbp", "Ubc", "Hmbs", "Ywhaz", "Sdha", "Gusb"]
PANELS = readj(HERE / "compartment_plan.json")["features"]


def design(study):
    lookup = samples(DIRECTORY / (study + "_family.soft.gz"))
    by_title = {field(part, "title"): gsm for gsm, part in lookup.items()}
    scales = ["CPM", "RPKM"]
    if study == STUDIES[0]:
        groups = [
            ("Unwounded", 0, "NW"),
            ("16hpw", 16 / 24, "16H"),
            ("1.5dpw", 1.5, "1_5D"),
            ("3dpw", 3, "3D"),
        ]
    else:
        groups = [("BackSkin", 0, "wt_BS_"), ("5DayWound", 5, "wt_5dw_")]
    records = []
    for name, day, stub in groups:
        for i in [1, 2, 3]:
            if study == STUDIES[0]:
                title = f"Mouse Skin SCA1+ Fibroblasts, {name}, {i}"
                verify = "SCA1+ Fibroblasts"
            else:
                title = f"{name}_fibroblast_WT_rep{i}"
                verify = "CD45-CD140a+"
            gsm = by_title[title]
            require(verify in lookup[gsm], "Cell purification")
            records.append(
                {
                    "study": study,
                    "gsm": gsm,
                    "column": stub + str(i),
                    "rep": i,
                    "day": day,
                    "title": title,
                    "unit": "mouse" if study == STUDIES[0] else "pool of three mice",
                    "scale": scales[STUDIES.index(study)],
                    "primary": day in [0, groups[-1][1]],
                }
            )
    return pd.DataFrame(records)


def levels(study, meta):
    path = DIRECTORY / FILES[STUDIES.index(study)]
    data = pd.read_csv(path, sep="\t", comment="#", index_col=0, keep_default_na=False)
    require(
        set(meta.column) <= set(data) and meta.column.is_unique and meta.gsm.is_unique, "Source mapping"
    )
    y = data[meta.column].astype(float)
    require(np.isfinite(y).all().all() and (y >= 0).all().all(), "Invalid abundance")
    raw = y.sum(axis=0)
    if study == STUDIES[0]:
        require((raw > 1000000).all() and (y % 1 == 0).all().all(), "Expected counts")
        y = y / raw * 1e6
        meta["assigned"] = raw.to_numpy().astype(int)
    symbols = y.index[~y.index.duplicated(keep=False)]
    genes = list(
        dict.fromkeys(
            [
                *TARGETS,
                *CONTROLS,
                "Cdc42ep4",
                *[
                    g
                    for k in ["interstitial", "chemokine", "matrix", "division", "fib", "ec", "my"]
                    for g in PANELS[k].split()
                ],
            ]
        )
    )
    require(set(TARGETS) <= set(symbols), "Unsupported target")
    return y.loc[[g for g in genes if g in symbols]].T.reset_index(drop=True)


def contrast(v):
    """All 20 assignments, with the three controls first in the input."""
    v = np.asarray(v, dtype=float)
    require(len(v) == 6 and np.isfinite(v).all(), "Require six valid independent profiles")
    change = v[3:].mean() - v[:3].mean()
    null = []
    for controls in combinations(range(6), 3):
        control = np.isin(np.arange(6), controls)
        null.append(v[~control].mean() - v[control].mean())
    leave = [np.delete(v[3:], j).mean() - v[:3].mean() for j in range(3)]
    leave += [v[3:].mean() - np.delete(v[:3], j).mean() for j in range(3)]
    return change, np.array(null), np.array(leave), v[3:] - v[:3]


def tail(null, obs):
    return (np.abs(null) >= abs(obs) - 1e-12).mean()


def primary(frame):
    tests = []
    parts = []
    for study in STUDIES:
        f = frame[(frame.study == study) & frame.primary].sort_values(["day", "rep"])
        require(
            f.day.eq(0).sum() == 3 and f.gsm.nunique() == 6 and f[["Rhoq", "Cdc42"]].min().min() > 0,
            "Unsupported primary measurement",
        )
        v = np.log2(f.Rhoq / f.Cdc42)
        obs, null, leave, pairs = contrast(v)
        tests.append(
            {
                "study": study,
                "control": 2 ** v.iloc[:3].mean(),
                "wound": 2 ** v.iloc[3:].mean(),
                "effect": obs,
                "fold": 2**obs,
                "omit_min": leave.min(),
                "omit_max": leave.max(),
                "permutations": len(null),
                "p": tail(null, obs),
                "higher": pairs[pairs > 0].size,
            }
        )
        parts.append((obs, null, leave, pairs))
    a, b = parts
    joint = (a[0] + b[0]) / 2
    null = (a[1][:, None] + b[1]) / 2
    signs = np.array(list(product([1, -1], repeat=6)))
    paired = signs @ np.r_[a[3], b[3]] / 6
    omit = np.r_[a[2] + b[0], b[2] + a[0]] / 2
    require(np.isclose(paired[0], joint) and np.isclose(null[0, 0], joint), "Observed assignment")
    p = tail(null, joint)
    tests.append(
        {
            "study": "equal",
            "effect": joint,
            "fold": 2**joint,
            "omit_min": omit.min(),
            "omit_max": omit.max(),
            "permutations": null.size,
            "p": p,
            "p_suffix": tail(paired, joint),
            "higher": sum(t["higher"] for t in tests),
        }
    )
    passed = p < 0.05 and all(t["effect"] > 0 and t["omit_min"] > 0 for t in tests[:2])
    return pd.DataFrame(tests), bool(passed)


def summarize(group, levels):
    rows = []
    for day in sorted(group.day.unique()):
        if day == 0:
            continue
        start = levels[group.day == 0]
        end = levels[group.day == day]
        pos = (start.min() > 0) & (end.min() > 0)
        diff = np.log2(end.loc[:, pos]).mean() - np.log2(start.loc[:, pos]).mean()
        refs = diff.index.intersection(CONTROLS)
        require(len(refs) >= 5, "Missing controls")
        offset = diff[refs].median()
        for gene in levels.columns:
            rows.append(
                {
                    "study": group.study.iloc[0],
                    "day": day,
                    "gene": gene,
                    "scale": group.scale.iloc[0],
                    "n_control": len(start),
                    "n_case": len(end),
                    "a": start[gene].mean(),
                    "b": end[gene].mean(),
                    "delta": diff.get(gene, np.nan),
                    "reference_median": offset,
                    "adjusted": diff.get(gene, np.nan) - offset,
                    "controls": len(refs),
                }
            )
    return pd.DataFrame(rows)


def main():
    require(sha(PLAN) == PLAN_SHA, "Changed decision criteria")
    files, urls = fetch(PINS)
    combined = []
    checks = []
    for study in STUDIES:
        meta = design(study)
        signals = levels(study, meta)
        checks.append(summarize(meta, signals))
        profiles = pd.concat([meta, signals], axis=1)
        combined.append(profiles.assign(ratio=signals.Rhoq / signals.Cdc42))
    values = pd.concat(combined, ignore_index=True)
    trials, passed = primary(values)
    print(
        values[["study", "gsm", "column", "day", *TARGETS, "ratio"]].round(4).to_string(index=False),
        flush=True,
    )
    print(trials.to_string(index=False), passed, flush=True)
    report = [
        tab("sorted_profiles", values),
        tab("sorted_tests", trials),
        tab("sorted_changes", pd.concat(checks, ignore_index=True)),
    ]
    finish(
        "sorted_test",
        report,
        [Path(__file__), PLAN, HERE / "compartment_plan.json", HERE / "public_files.py"],
        files,
        public=urls,
        success=passed,
        scope="Independent physical cell enrichments. Joint two-sided test of one ratio.",
    )


if __name__ == "__main__":
    main()
