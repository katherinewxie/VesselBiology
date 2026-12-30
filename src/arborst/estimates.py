"""Design-based summaries of the frozen proxy evaluation.

All measurements here concern technical errors. No cell type is an outcome.
The sampling stratum is section by depth, with unequal field probabilities.
Totals use inverse inclusion weights *inside* each donor. The donor is the
resampling unit. An enriched challenge field never enters a primary estimate.
"""

from __future__ import annotations

from itertools import chain

import numpy as np
import pandas as pd

from . import metrics as met
from .common import require
from .score_fields import DIST_KEYS, STRESS_METHODS, TREATMENTS

ID = ["design", "fold", "role", "sample", "lineage", "method", "variant", "donor"]
SCREEN = {
    "boundary_f1_5um": "min_boundary_f1",
    "instance_f1_50": "min_instance_f1",
    "band_agreement": "min_band_agreement",
    "band_recall": "min_positive_recall",
}
STRATA = [
    "depth",
    "slide",
    "condition",
    "registration",
    "stain",
    "immune_context",
    "linkage",
    "label_support",
    "challenge",
]
FOCUS = [
    "boundary_f1_2um",
    "boundary_f1_5um",
    "boundary_f1_10um",
    "precision_5um",
    "recall_5um",
    "hd95_um",
    "instance_f1_50",
    "instance_recall_50",
    "instance_f1_25",
    "split_rate",
    "merge_rate",
    "false_positive_mm2_50",
    "band_agreement",
    "band_recall",
    "band_false_inclusion",
    "band_signed_bias",
    "relative_length_error",
    "absolute_relative_length_error",
    "relative_count_error",
    "wall_dice",
    "lumen_dice",
    "known_fraction",
    "abstained_fraction",
    "lumen_abstained_fraction",
    "deployment_coverage",
    "selective_f1_5um",
    "caliber_mae_um",
]


def context_groups(context, cfg):
    """A single within-donor density cut for both lineages, learned from primary fields."""
    x = context.copy()
    require(not x.duplicated(["field_id", "lineage"]).any(), "Repeated context")
    for k in ["donor", "section", "sample", "weight", "immune_per_mm2", "domain_um2", "cell_coverage"]:
        require((x.groupby("field_id")[k].nunique(dropna=False) == 1).all(), "Field context mismatch")
    base = x.drop_duplicates("field_id")
    primary = base.loc[base["sample"] == "primary"]
    split = primary.groupby("donor").immune_per_mm2.median()
    x["immune_median_per_mm2"] = x.donor.map(split)
    unavailable = x.immune_per_mm2.isna() | x.immune_median_per_mm2.isna()
    x["immune_context"] = np.where(
        unavailable,
        "unavailable",
        np.where(x.immune_per_mm2 > x.immune_median_per_mm2, "above_median", "at_or_below_median"),
    )
    x["linkage"] = np.select(
        [x.cell_coverage.isna(), x.cell_coverage < 0.5, x.cell_coverage == 1],
        ["no_cells", "under_half", "complete"],
        default="partial",
    )
    x["known_fraction"] = x.known_um2 / x.domain_um2
    x["label_support"] = np.where(
        x.known_fraction >= cfg["decision"]["min_known_fraction"], "at_or_above_floor", "below_floor"
    )
    return x


def check_fields(fields, context, ledger, mode):
    """Require complete sample, support and predictor coverage before pooling."""
    require(not fields.duplicated(ID + ["field_id"]).any(), "Duplicate field result")
    require(set(fields.lineage) == {"blood", "lymphatic"}, "Missing lineage")
    require((fields.weight >= 1).all() and np.isfinite(fields.weight).all(), "Bad field weights")
    require((fields.loc[fields["sample"] == "challenge", "weight"] == 1).all(), "Weighted challenge")
    require(
        (fields.band_tp + fields.band_fn == fields.null_band_positives).all(), "Reference cells changed"
    )
    require((fields.band_n >= fields.null_band_n).all(), "Dropped cell in band")
    require(
        (fields.band_tp + fields.band_fp + fields.band_fn + fields.band_tn == fields.band_n).all(),
        "Band count",
    )
    require(
        (fields.wall_area >= fields.abstain_area).all()
        and (fields.domain_area >= fields.wall_area).all(),
        "Incorrect abstention area",
    )
    require((fields.lumen_area >= fields.lumen_abstain_area).all(), "Incorrect opening coverage")
    match = fields.merge(
        context[
            ["field_id", "lineage", "section", "donor", "sample", "weight", "domain_um2", "known_um2"]
        ],
        on=["field_id", "lineage", "section", "donor", "sample", "weight"],
        how="left",
        validate="m:1",
    )
    require(
        (match.wall_area == match.known_um2).all() and (match.domain_area == match.domain_um2).all(),
        "Changed physical support",
    )
    base = fields.loc[~fields.variant.isin(["dilate_1um", "erode_1um"])]
    grouped = base.groupby(["field_id", "lineage"])[
        [
            "ref_um",
            "n_ref",
            "wall_ref",
            "lumen_ref",
            "wall_area",
            "lumen_area",
            "null_band_n",
            "null_band_positives",
        ]
    ]
    require(grouped.nunique(dropna=False).eq(1).all().all(), "Methods disagree about reference field")
    key = ["section", "donor", "fold", "design", "role", "method", "variant"]
    by_section = {s: set(a.field_id) for s, a in context.groupby("section")}
    by_primary = {
        s: set(a.field_id) for s, a in context[context["sample"].eq("primary")].groupby("section")
    }
    roster = {}
    for r in ledger.itertuples():
        ids = by_section[r.section] if r.role == "test" else by_primary[r.section]
        prefix = tuple(getattr(r, k) for k in key[:-1])
        roster[(*prefix, r.variant)] = ids
        if (
            r.role == "test"
            and r.design in ("LODO", "pilot")
            and r.method in STRESS_METHODS
            and r.variant == "base"
        ):
            for v in TREATMENTS:
                roster[(*prefix, v)] = ids
    counts = fields.groupby(key)
    require(set(counts.groups) == set(roster), "Missing scoring condition")
    for k, t in counts:
        require(
            set(t.field_id) == roster[k] and len(t) == len(roster[k]) * 2,
            "Incomplete field-by-class prediction",
        )
    if mode == "full":
        require(not fields.donor.eq("BK22").any(), "Development leakage into benchmark")


def totals(df, cols):
    weights = df.weight.to_numpy(float)
    require(
        len(weights) > 0 and (weights > 0).all() and np.isfinite(weights).all(), "Invalid design weight"
    )
    stats = df[cols].to_numpy(float)
    require(np.isfinite(stats).all(), "Missing field counts")
    return dict(zip(cols, weights @ stats, strict=True))


def wall_sensitivity(values, variant):
    """Opening labels are undefined after the enclosed wall is perturbed."""
    if variant in ("erode_1um", "dilate_1um"):
        for key in values:
            if any(t in key for t in ("lumen", "caliber", "pair_width")):
                values[key] = np.nan
    return values


def pooled(df, cols, cfg, *, groups=ID, distances=True):
    """Do not average ratios across levels or weight donors by their cell counts."""
    results = []
    for key, g in df.groupby(groups, sort=True, dropna=False):
        require(
            g.donor.nunique() == 1 and g["sample"].nunique() == 1, "Collapsed multiple donors or samples"
        )
        require(g.field_id.is_unique, "Repeated field within a donor estimate")
        s = totals(g, cols)
        v = met.ratios(s, cfg["metrics"])
        if distances:
            rows = g[list(DIST_KEYS)].to_dict("records")
            v.update(met.distance_ratios(rows, g.weight.to_numpy(float)))
        obs = dict(
            n_fields=len(g),
            n_sections=g.section.nunique(),
            observed_ref_fragments=int(g.n_ref.sum()),
            observed_pred_fragments=int(g.n_pred.sum()),
            observed_band_cells=int(g.band_n.sum()),
            observed_empty_fields=int(g.empty_n.sum()),
            observed_empty_false_positives=int(g.empty_fp.sum()),
            observed_empty_area_mm2=g.empty_um2.sum() / 1e6,
            observed_domain_mm2=g.domain_area.sum() / 1e6,
            observed_known_mm2=g.wall_area.sum() / 1e6,
            observed_caliber_pairs=int(g.n_pair_width.sum()),
            observed_lumen_positive_um2=int(g.lumen_ref.sum()),
            observed_wall_positive_um2=int(g.wall_ref.sum()),
        )
        results.append(
            {**dict(zip(groups, key, strict=True)), **wall_sensitivity({**obs, **v}, g.variant.iloc[0])}
        )
    return pd.DataFrame(results)


def screen_one(inner, expected, decision):
    """Choose within a single fold using validation proxy scores only."""
    require(
        set(inner.role) == {"validation"}
        and set(inner["sample"]) == {"primary"}
        and set(inner.lineage) == {"blood"}
        and set(inner.variant) == {"base"}
        and inner.fold.nunique() == 1,
        "Inner screen received non-validation data",
    )
    require(
        set(inner.method) == set(decision["priority"])
        and not inner.duplicated(["method", "donor"]).any(),
        "Missing or duplicate candidates",
    )
    require(set(inner.donor).issubset(expected), "Outer donor entered inner screen")
    candidates = []
    for method in decision["priority"]:
        a = inner[inner.method == method].sort_values("donor")
        row = {
            "method": method,
            "fold": a.fold.iloc[0],
            "design": a.design.iloc[0],
            "donors": "|".join(sorted(expected)),
            "n_donors": len(a),
            "complete": set(a.donor) == expected,
        }
        fails = []
        for metric, limit in SCREEN.items():
            values = a[metric].to_numpy(float)
            row[metric] = float(values.mean()) if len(values) and np.isfinite(values).all() else np.nan
            if not np.isfinite(row[metric]):
                row["complete"] = False
            if not row[metric] >= decision[limit]:
                fails.append(metric)
        row["met_screen"] = row["complete"] and not fails
        row["failed_metrics"] = "|".join(fails)
        candidates.append(row)
    eligible = [x for x in candidates if x["met_screen"]]
    choice = "abstain"
    if eligible:
        best = max(x["boundary_f1_5um"] for x in eligible)
        choice = next(
            x["method"]
            for x in eligible
            if best - x["boundary_f1_5um"] <= decision["tie_within"] + 1e-12
        )
    for r in candidates:
        r.update(choice=choice, selected=r["method"] == choice)
    return candidates


def choose(inner, folds, cfg, mode):
    if mode == "pilot":
        require(inner.empty, "No proxy model selection on development tissue")
        return pd.DataFrame(
            columns=[
                "design",
                "fold",
                "method",
                "donors",
                "n_donors",
                "complete",
                *SCREEN,
                "met_screen",
                "failed_metrics",
                "choice",
                "selected",
            ]
        ), {}
    require(set(inner.role) == {"validation"}, "Mixing outer scores into selection")
    candidates = []
    for f, t in folds.groupby("fold"):
        valid = set(t[t.role == "validation"].donor)
        require(valid.isdisjoint(set(t[t.role == "test"].donor)), "Leaking split")
        a = inner[(inner.fold == f) & inner.lineage.eq("blood")]
        candidates.extend(screen_one(a, valid, cfg["decision"]))
    screen = pd.DataFrame(candidates)
    return screen, screen.set_index("fold").choice.to_dict()


def blank_prediction(fields, cols):
    """All-abstain policy on observed truth. No positive denominator is discarded."""
    blank = fields.copy()
    retain = {
        "ref_um",
        "n_ref",
        "empty_n",
        "empty_um2",
        "domain_area",
        "wall_area",
        "lumen_area",
        "wall_ref",
        "lumen_ref",
        "null_band_positives",
        "null_band_n",
    }
    transient = [c for c in cols if c not in retain]
    blank[transient] = 0
    blank["abstain_area"] = blank.wall_area
    blank["lumen_abstain_area"] = blank.lumen_area
    blank["ref_unpaired_um"] = blank.ref_um
    blank["band_n"] = blank.null_band_n
    blank["band_fn"] = blank.null_band_positives
    blank["band_tn"] = blank.null_band_n - blank.null_band_positives
    blank["ref_d"] = [np.full(len(w), np.inf) for w in blank.ref_w]
    for key in ["pred_d", "pred_w"]:
        blank[key] = [np.empty(0, dtype=float) for _ in range(len(blank))]
    return blank


def policy_rows(test, cols, choices):
    """Compare the entire procedure and, separately, only its non-abstaining decisions."""
    if not choices:
        return test.iloc[:0]
    require(set(test.role) == {"test"} and set(test.fold) == set(choices), "Incomplete procedure")
    rows = []
    for fold, g in test[test.variant == "base"].groupby("fold"):
        choice = choices[fold]
        require(choice in ("A", "B", "C", "abstain"), "Invalid decision")
        a = g[g.method == ("A" if choice == "abstain" else choice)]
        require(set(a.field_id) == set(g.field_id), "Missing field in policy")
        if choice == "abstain":
            a = blank_prediction(a, cols)
        else:
            rows.append(a.assign(method="policy_selected"))
        rows.append(a.assign(method="policy"))
    return pd.concat(rows, ignore_index=True)


def centroid_estimates(table):
    cols = ["band_n", "band_tp", "band_fp", "band_fn", "band_tn"]
    rows = []
    for key, g in table.groupby(["donor", "sample", "lineage"]):
        v = met.band_ratios(totals(g, cols))
        rows.append(
            dict(
                donor=key[0],
                sample=key[1],
                lineage=key[2],
                method="centroid",
                n_fields=len(g),
                observed_band_cells=int(g.band_n.sum()),
                **v,
            )
        )
    return pd.DataFrame(rows)


def pr_estimates(curves):
    keys = [*ID, "label", "threshold"]
    if curves.empty:
        return pd.DataFrame(
            columns=[*keys, "precision", "recall", "pred_um2", "tp_um2", "ref_um2", "n_fields"]
        )
    out = []
    for k, g in curves.groupby(keys):
        s = totals(g, ["pred", "tp", "ref"])
        out.append(
            dict(
                **dict(zip(keys, k, strict=True)),
                precision=met.ratio(s["tp"], s["pred"]),
                recall=met.ratio(s["tp"], s["ref"]),
                pred_um2=s["pred"],
                tp_um2=s["tp"],
                ref_um2=s["ref"],
                n_fields=len(g),
            )
        )
    return pd.DataFrame(out)


def strata(fields, context, cols, cfg):
    extra = ["immune_context", "linkage", "label_support"]
    base = fields[
        fields.design.isin(["LODO", "pilot"])
        & fields.method.isin([*STRESS_METHODS, "policy"])
        & fields.role.eq("test")
        & fields.variant.eq("base")
    ].copy()
    base = base.merge(
        context[["field_id", "lineage", *extra]], on=["field_id", "lineage"], validate="m:1"
    )
    tables = []
    for factor in STRATA:
        sample = "challenge" if factor == "challenge" else "primary"
        use = base[base["sample"] == sample].rename(columns={factor: "level"})
        if len(use):
            group = [*ID, "level"]
            v = pooled(use, cols, cfg, groups=group, distances=False)
            tables.append(v.assign(factor=factor))
    return pd.concat(tables, ignore_index=True)


def object_estimates(objects):
    keys = [*ID, "level"]
    rows = []
    for factor in ["size", "orientation", "ref_clipped"]:
        if objects.empty:
            break
        for k, g in objects.rename(columns={factor: "level"}).groupby(keys):
            w = g.weight.to_numpy(float)
            rows.append(
                dict(
                    **dict(zip(keys, k, strict=True)),
                    factor=factor,
                    n_fields=g.field_id.nunique(),
                    fragments=len(g),
                    weighted_fragments=w.sum(),
                    matched_50=int((g.pred_id50 > 0).sum()),
                    recall_50=np.average(g.pred_id50 > 0, weights=w),
                    recall_25=np.average(g.pred_id25 > 0, weights=w),
                    split_rate=np.average(g.degree > 1, weights=w),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            *keys,
            "factor",
            "n_fields",
            "fragments",
            "weighted_fragments",
            "matched_50",
            "recall_50",
            "recall_25",
            "split_rate",
        ],
    )


def field_metrics(test, cols, cfg):
    """Individual scores for inspection and illustrations only."""
    rows = []
    labels = [
        *ID,
        "section",
        "field_id",
        "depth",
        "condition",
        "slide",
        "challenge",
        "weight",
        "registration",
        "stain",
    ]
    for values in test[labels + cols + list(DIST_KEYS)].to_dict("records"):
        stats = {k: values.pop(k) for k in cols}
        dist = {k: values.pop(k) for k in DIST_KEYS}
        ratios = wall_sensitivity(met.ratios(stats, cfg["metrics"]), values["variant"])
        ratios.update(met.distance_ratios([dist], [1.0]))
        rows.append(
            {
                **values,
                **{
                    k: ratios[k]
                    for k in chain(
                        FOCUS,
                        [
                            "ref_um",
                            "pred_um",
                            "n_ref",
                            "n_pred",
                            "empty_n",
                            "empty_fp",
                            "wall_area",
                            "lumen_area",
                            "band_total",
                            "band_ref",
                            "band_pred",
                        ],
                    )
                },
            }
        )
    return pd.DataFrame(rows)
