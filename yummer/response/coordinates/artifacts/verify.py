"""Summarize individual technical diagnostics without a gene-specific background correction."""

import os

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ....core import ROOT, SAMPLES, check, hashes, private
from .. import RESULTS
from ..aggregate import fold, ratio
from . import CONTROLS, DEST, FOCUS, GENES, HERE, PLAN, PRIVATE


def read(name):
    base = PRIVATE / name
    meta = readj(base / "receipt.json")
    require(
        meta["sample"] == name
        and meta["prior"] == sha(RESULTS / "verification.json")
        and meta["transcript_sha256"] == readj(RESULTS / "verification.json")["transcript_sha256"][name],
        "Technical source chain",
    )
    check(base, meta["files"])
    check(HERE, meta["code"])
    d = pd.read_parquet(base / "book.parquet").set_index("code")
    with np.load(base / "hist.npz") as z:
        hist, words = z["counts"], z["words"]
        require(len(z["fields"]) == len(hist), "Field keys")
    require(
        np.array_equal(hist.sum(axis=(0, 1))[4:], d.loc[words, "Q20"].to_numpy())
        and np.array_equal(hist.sum(axis=(0, 1))[1:4], d.groupby("category").Q20.sum().loc[CONTROLS])
        and hist[:, :, 0].sum() == d[d.category == "predesigned_gene"].Q20.sum()
        and d.Q20.sum() == meta["Q20_including_controls"],
        "Codeword histogram mismatch",
    )
    return meta, d, hist, words


def distribution(a):
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def background(d, area_mm2):
    """All unordered pairs of different codes. Overlapping combinations are descriptive."""
    rows = {}
    for key in CONTROLS:
        control = d[d.category == key]
        target = control.groupby("symbol").Q20.sum().to_numpy()
        codes = control.Q20.to_numpy()
        i, j = np.triu_indices(len(codes), k=1)
        pairs = codes[i] + codes[j]
        require(
            len(pairs) * 2 == len(codes) * (len(codes) - 1)
            and np.isclose(pairs.mean(), 2 * codes.mean())
            and target.sum() == codes.sum(),
            "Control combination accounting",
        )
        rows[key] = {
            "codes": len(codes),
            "targets": len(target),
            "total": int(codes.sum()),
            "zero_codes": int((codes == 0).sum()),
            "per_target": distribution(target),
            "per_code": distribution(codes),
            "pair": distribution(pairs),
            "pair_mm2": distribution(pairs / area_mm2),
        }
    return rows


def quintiles(hist):
    """Group native depth bins by midrank within each field. All RNA has a rank."""
    mass = hist[:, :, 0].astype("i8")
    cum = np.cumsum(mass, axis=1)
    denominator = np.maximum(1, cum[:, -1:])
    rank = np.minimum(4, (5 * (2 * cum - mass)) // (2 * denominator))
    out = np.zeros((5, hist.shape[-1]), "i8")
    good = mass.sum(axis=1) > 0
    np.add.at(out, rank[good].ravel(), hist[good].reshape(-1, hist.shape[-1]))
    require(
        out[:, 0].sum() == mass.sum()
        and (out[:, 0] > 0).all()
        and np.array_equal(out.sum(axis=0), hist[good].sum(axis=(0, 1))),
        "Depth group partition",
    )
    return out


def tables(meta, d, hist, words):
    code_labels = ["cw_" + str(c) for c in words]
    cols = ["genic", *CONTROLS, *code_labels]
    step = PLAN["z_width_um"]
    a, b = meta["bounds"]
    levels = np.arange(a, b, step)
    native = hist.sum(axis=0).reshape(len(levels), step * meta["bins_per_um"], len(cols)).sum(axis=1)
    data = {}
    for key, axis, values in [
        ("field", np.arange(len(hist)), hist.sum(axis=1)),
        ("depth", levels, native),
        ("rank", np.arange(1, 6), quintiles(hist)),
    ]:
        frame = pd.DataFrame(values, index=axis, columns=cols)
        for g in GENES:
            selected = ["cw_" + str(c) for c in d.index[d.symbol == g]]
            frame[g] = frame[selected].sum(axis=1)
            require(frame[g].sum() == d.loc[d.symbol == g, "Q20"].sum(), "Regional gene count")
        frame["share"] = frame.genic / frame.genic.sum()
        frame["substantial"] = frame.share >= PLAN["min_fraction"]
        data[key] = frame
    return data


def details(fov, x, keys):
    """Check that a small number of fields is not solely responsible for the observation."""
    total, n = fov[x].sum(), fov.genic.sum()
    substantial = fov.substantial
    present = fov.genic > 0
    remaining = 1e4 * (total - fov[x]) / (n - fov.genic)
    major = fov[substantial]
    return {
        "fields_with_gene": int((fov[x] > 0).sum()),
        "fields_with_genic": int(present.sum()),
        "major": len(major),
        "major_pct_genic": 100 * major.genic.sum() / n,
        "major_with_gene": int((major[x] > 0).sum()),
        "major_with_all_codes": int((major[keys] > 0).all(axis=1).sum()),
        "max_gene_share_pct": ratio(100 * fov[x].max(), total),
        "field_omit10k": [float(remaining.min()), float(remaining.max())],
        "major_per10k": distribution((major[x] * 1e4 / major.genic).to_numpy()),
    }


def common_rates(both, axis, x):
    a, b = (q[axis] for q in both)
    bins = a.index[a.substantial].intersection(b.index[b.substantial])
    require(len(bins) > 0, "No common depth bins")
    aa, bb = a.loc[bins], b.loc[bins]
    w = aa.genic * bb.genic / (aa.genic + bb.genic)
    values = [list((f[x] * 1e4 / f.genic).to_numpy()) for f in [aa, bb]]
    matched = [np.average(v, weights=w) for v in values]
    return {
        "bins": bins.tolist(),
        "genic_share_pct": [100 * j.loc[bins, "share"].sum() for j in [a, b]],
        "counts": [f[x].to_list() for f in [aa, bb]],
        "genic": [f.genic.to_list() for f in [aa, bb]],
        "per10k": values,
        "folds": [fold(s, r) for s, r in zip(*values, strict=True)],
        "standardized_per10k": matched,
        "standardized_fold": fold(*matched),
    }


def summary(both, codebooks, areas, g):
    identifiers = codebooks[0].index[codebooks[0].symbol == g]
    names = ["cw_" + str(v) for v in identifiers]
    codes = []
    for key, word in zip(names, identifiers, strict=True):
        n = [int(d.loc[word, "Q20"]) for d in codebooks]
        more = [int(d.loc[word, "Q30"]) for d in codebooks]
        rates = [k / area for k, area in zip(n, areas, strict=True)]
        q30_rates = [k / area for k, area in zip(more, areas, strict=True)]
        codes.append(
            {
                "code": int(word),
                "Q20": n,
                "Q30": more,
                "mm2": rates,
                "fold_area": fold(*rates),
                "Q30_fold_area": fold(*q30_rates),
                "major_with_code": [
                    int((j["field"].loc[j["field"].substantial, key] > 0).sum()) for j in both
                ],
            }
        )
    fields = [details(j["field"], g, names) for j in both]
    s, r = [f["field_omit10k"] for f in fields]
    return {
        "codes": codes,
        "field": fields,
        "field_omit_fold": [ratio(r[0], s[1]), ratio(r[1], s[0])],
        "depth": common_rates(both, "depth", g),
        "rank": common_rates(both, "rank", g),
    }


def main():
    private(DEST)
    data = []
    controls = []
    books = []
    areas = []
    codeframes = []
    proof = {}
    for name in SAMPLES:
        meta, d, hist, words = read(name)
        area = meta["area_um2"] / 1e6
        background_info = background(d, area)
        checks = tables(meta, d, hist, words)
        data.append(checks)
        books.append(d)
        areas.append(area)
        controls.append(background_info)
        codeframes.append(
            d[d.symbol.isin(GENES) | d.category.isin(CONTROLS)].assign(sample=name).reset_index()
        )
        proof[name] = {
            "labels_checked": meta["Q20_including_controls"],
            "genes_per_quality": meta["genes_verified"],
            "codes": len(d),
            "transcript_sha256": meta["transcript_sha256"],
            "fov_locations_sha256": meta["fov_sha256"],
            "scan_job": meta["job"],
        }
    require(
        books[0][["symbol", "category"]].equals(books[1][["symbol", "category"]]), "Codebooks differ"
    )
    study = readj(RESULTS / "summary.json")
    measurements = {k: summary(data, books, areas, k) for k in GENES}
    for k, value in measurements.items():
        require(
            np.array_equal(
                np.sum([x["Q20"] for x in value["codes"]], axis=0), study["metrics"][k]["count"]
            ),
            "Independent marker count",
        )
    document = {
        "study": PLAN["id"],
        "order": SAMPLES,
        "lead": FOCUS,
        "area_mm2": areas,
        "controls": controls,
        "genes": measurements,
    }
    for axis in ["field", "depth", "rank"]:
        joined = pd.concat(
            [
                x[axis].rename_axis("bin").reset_index().assign(sample=n)
                for x, n in zip(data, SAMPLES, strict=True)
            ],
            ignore_index=True,
        )
        tsv(joined, DEST / (axis + ".tsv"))
    tsv(pd.concat(codeframes, ignore_index=True), DEST / "codes.tsv")
    writej(DEST / "summary.json", document)
    files = [DEST / k for k in ["codes.tsv", "field.tsv", "depth.tsv", "rank.tsv", "summary.json"]]
    scripts = [HERE / "plan.json", *sorted(HERE.glob("*.py"))]
    sources = [
        RESULTS / "verification.json",
        RESULTS / "summary.json",
        *[PRIVATE / n / "receipt.json" for n in SAMPLES],
    ]
    writej(
        DEST / "verification.json",
        {
            "status": "verified",
            "study": PLAN["id"],
            "checks": proof,
            "job": os.getenv("SLURM_JOB_ID"),
            "files": hashes(ROOT, [str(k.relative_to(ROOT)) for k in files]),
            "scripts": hashes(ROOT, [str(k.relative_to(ROOT)) for k in scripts]),
            "sources": hashes(ROOT, [str(k.relative_to(ROOT)) for k in sources]),
            "summary_sha256": sha(DEST / "summary.json"),
        },
    )
    print("Verified", PLAN["id"], sha(DEST / "summary.json"))
    print(FOCUS, measurements[FOCUS])
    print(controls)


if __name__ == "__main__":
    main()
