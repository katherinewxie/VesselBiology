"""Challenge the selected fibroblast ratio by wound region and on whole skin."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require

from . import public_files
from .base import HERE, TARGETS, finish, tab

SOURCES = HERE / "geography_sources.json"
PLAN = HERE / "geography_plan.json"
PAIRS = ["Rhoq/Rhoj", "Rhoq/Cdc42", "Rhoj/Cdc42"]
PANELS = {
    "fibroblast": "Pdgfra Dcn Lum Col1a1 Col1a2 Col3a1 Dpt",
    "myeloid": "Lyz2 Tyrobp Csf1r Lst1 Adgre1",
    "epidermal": "Krt14 Krt5 Krt1 Krt10 Krt17 Krt6a",
    "reference": "Hprt Ppia Tbp Ubc Hmbs Ywhaz Sdha Gusb",
}
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5397nnn/"


def profile(x, **labels):
    """The ratio uses two observed values in original assay units."""
    require(
        set(TARGETS) <= set(x.index)
        and x.index.isin(TARGETS).sum() == 3
        and np.isfinite(x.values).all()
        and (x >= 0).all(),
        "Invalid or ambiguous target",
    )
    out = labels | dict(genes=len(x), output=x.sum(), **x.loc[TARGETS].to_dict())
    for key, genes in PANELS.items():
        markers = genes.split()
        require(
            len(x[x.index.isin(markers)]) == len(markers) and set(markers) <= set(x.index),
            "Panel " + key,
        )
        values = x.loc[markers]
        out[key] = (
            values.sum()
            if key != "reference"
            else np.exp(np.log(values).mean())
            if values.min() > 0
            else np.nan
        )
    for pair in PAIRS:
        a, b = pair.split("/")
        out[pair] = x[a] / x[b] if min(x[a], x[b]) > 0 else np.nan
    return out


def fibroblasts(paths):
    geo = public_files.samples(paths["GSE178758_family.soft.gz"])
    rows = []
    matrices = {}
    for i in range(6):
        gsm = f"GSM539714{i}"
        region = ["Unwounded", "Inner POD7", "Outer POD7"][i // 2]
        part = geo[gsm]
        title = public_files.field(part, "title")
        url = public_files.field(part, "supplementary_file_1").replace("ftp://", "https://")
        name = url.split("/")[-1]
        require(
            title.startswith("bulk RNA-seq " + region + " [B6")
            and "cell type: Fibroblasts" in part
            and "isolated from fresh specimens using FACS" in part
            and url == GEO + gsm + "/suppl/" + name
            and name.split("_")[0] == gsm
            and "Counts matrix" in part,
            "Sorted source",
        )
        x = pd.read_csv(paths[name], index_col=0, keep_default_na=False)["x"]
        require(
            len(x) == 25904 and (not i or x.index.equals(matrices["GSM5397140"].index)),
            "Feature alignment",
        )
        matrices[gsm] = x
        rows.append(
            profile(
                x,
                study="GSE178758",
                gsm=gsm,
                region=region,
                condition="intact" if i < 2 else "wound",
                library=i % 2 + 1,
                unit="deposited counts",
            )
        )
    m = pd.DataFrame({k: v.to_numpy() for k, v in matrices.items()})
    return rows, pd.DataFrame(np.log1p(m).corr()).rename_axis("gsm").reset_index()


def tissue(paths):
    geo = public_files.samples(paths["GSE151850_family.soft.gz"])
    mat = pd.read_csv(
        paths["GSE151850_AllSamples.GeneExpression.FPKM.txt.gz"], sep="\t", keep_default_na=False
    ).set_index("Symbol")
    require(len(geo) == 24 and len(mat.columns) == 27, "Tissue study dimension")
    rows = []
    for gsm, part in sorted(geo.items()):
        title = public_files.field(part, "title")
        q = re.fullmatch(
            r"Mouse ([1-4]) (Abdomen|Back|Cheek) (Control|Wound) \[(M[1-4][ABC][CW])\]", title
        )
        require(q and "Whole tissue" in part and "24 Samples" in part, "Tissue metadata")
        i, site, condition, key = q.groups()
        require(key == "M" + i + site[0] + condition[0], "Code conflicts with sample")
        rows.append(
            profile(
                mat[key + "_FPKM"],
                study="GSE151850",
                gsm=gsm,
                region=site,
                condition="intact" if condition == "Control" else "wound",
                library=int(i),
                unit="FPKM",
            )
        )
    return rows


def contrast(frame):
    data = []
    pairs = []
    for study, block in frame.groupby("study"):
        matched = study == "GSE151850"
        for site in block.loc[block.condition == "wound", "region"].unique():
            left = block[
                block.region.eq(site if matched else "Unwounded") & block.condition.eq("intact")
            ]
            right = block[block.region.eq(site) & block.condition.eq("wound")]
            a, b = (f.set_index("library", verify_integrity=True).sort_index() for f in (left, right))
            require(
                len(a) == len(b) == (4 if matched else 2) and a.index.equals(b.index), "Tissue units"
            )
            values = PAIRS + TARGETS + list(PANELS)
            if matched:
                for i in a.index:
                    pairs.append(
                        dict(
                            site=site,
                            library=i,
                            control=a.loc[i, "gsm"],
                            wound=b.loc[i, "gsm"],
                            **{
                                key: b.loc[i, key] / a.loc[i, key] if a.loc[i, key] > 0 else np.nan
                                for key in values
                            },
                        )
                    )
            for key in values:
                s = a[key].to_numpy(dtype=float)
                r = b[key].to_numpy(dtype=float)
                require((s > 0).all() and (r > 0).all(), f"Unsupported {site} {key}")
                # All values are positive. No replacements, no weighting by RNA yield.
                x, y = np.log2(s), np.log2(r)
                diff = y.mean() - x.mean()
                drop_a = (x.sum() - x) / (len(x) - 1)
                drop_b = (y.sum() - y) / (len(y) - 1)
                leave = drop_b - drop_a if matched else np.r_[y.mean() - drop_a, drop_b - x.mean()]
                data.append(
                    {
                        "study": study,
                        "region": site,
                        "measure": key,
                        "matched": matched,
                        "n_intact": len(s),
                        "n_wound": len(r),
                        "control": 2 ** x.mean(),
                        "wound": 2 ** y.mean(),
                        "delta": diff,
                        "fold": 2**diff,
                        "omit_low": 2 ** leave.min(),
                        "omit_high": 2 ** leave.max(),
                        "positive": int((r > s).sum()) if matched else np.nan,
                    }
                )
    return pd.DataFrame(data), pd.DataFrame(pairs)


def main():
    pins = readj(SOURCES)
    urls = {k: GEO + k[:10] + "/suppl/" + k for k in pins if k.startswith("GSM")}
    files, sources = public_files.fetch(pins, urls)
    paths = {p.name: p for p in files}
    sorted_cells, cor = fibroblasts(paths)
    all_rows = pd.DataFrame([*sorted_cells, *tissue(paths)])
    results, pairs = contrast(all_rows)
    r = results[results.measure == "Rhoq/Rhoj"]
    print(r.to_string(index=False), flush=True)
    primary = r[r.study == "GSE178758"]
    require(len(primary) == 2 and len(r) == 5, "Outcome counts")
    tables = [
        tab("geography_profiles", all_rows),
        tab("geography_results", results),
        tab("geography_correlations", cor),
        tab("geography_pairs", pairs),
    ]
    finish(
        "geography",
        tables,
        [Path(__file__), Path(public_files.__file__), SOURCES, PLAN],
        files,
        public_sources=sources,
        success=bool((primary.omit_low > 1).all() and (primary.fold > 1).all()),
        limitation="Six sorted profiles with uncertain independence, 12 matched whole-tissue comparisons. Separate from earlier synthesis.",
    )


if __name__ == "__main__":
    main()
