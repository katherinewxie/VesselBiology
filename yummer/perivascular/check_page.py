"""Read both locally installed HTML editions independently after a verified build.

Compare every marker overlay with forward-binned wall pixels, and each plotted
condition and aggregate table with the signed source measurements. Includes no
per-segment output. Run from the repository root using yummer/run.sbatch.
"""

import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, writej
from reporting.perivascular import BANDS, CATEGORIES, COMPARATORS, SAMPLES

from ..core import CACHE, OUT
from .base import RESULTS, WORK

REC = Path("runs/illustrated")
SIDES = ("S", "R")


def table(p):
    return pd.read_csv(p, sep="\t", keep_default_na=False, float_precision="round_trip")


def read_page(page, prefix):
    path = Path("reports") / (page + ".html")
    b = REC / (prefix + "browser.json")
    receipt = readj(REC / (prefix + "report.json"))
    browser = readj(b)
    digest = sha(path)
    require(
        receipt["status"] == browser["status"] == "verified"
        and receipt["full_screenshots"]
        and digest == receipt["sha256"] == browser["html_sha256"] == browser["local_copy_sha256"]
        and sha(b) == receipt["browser_sha256"]
        and receipt["html"] == str(path)
        and path.stat().st_size == receipt["bytes"]
        and not browser["errors"],
        "Stale build " + page,
    )
    raw = path.read_bytes()
    token = b'<script id="ym-data" type="application/json">'
    require(raw.count(token) == 1 and b"@@PV_" not in raw, "Unresolved report payload")
    payload = json.loads(raw.split(token, 1)[1].split(b"</script>", 1)[0])["pv"]
    proofs = browser["sizes"]
    require(set(proofs) == {"390", "1440"}, "Viewports")
    counts = {}
    for width, capture in proofs.items():
        it = capture["interactive"]
        test = it["mouse"]["perivascular"]
        require(
            not it["errors"]
            and not it["requests"]
            and test["version"] == payload["version"]
            and test["follow"] == payload["follow"]
            and test["downloads"] == 8
            and test["area"] == 6
            and test["image"] == payload["image"]
            and test["images"] == 48
            and test["rings"] == 12
            and test["index"] == 6
            and test["coincidence"] == 5
            and test["charts"] == test["hovers"] == 8,
            "Probe evidence",
        )
        files = capture["screenshots"]
        for section in [
            "pv",
            "pv-gradient",
            "pv-atlas",
            "pv-co-figure",
            "pv-index-figure",
            "pv-area-figure",
            "pv-focus",
            "pv-next",
        ]:
            require(section in files, "Missing blood wall screenshot")
        counts[width] = len(files)
    return payload, {"html_sha256": digest, "browser_sha256": sha(b), "screens": counts}


def overlay(name, plane, pins):
    ids = OUT / name / "base/maps.npz"
    tissue = CACHE / name / "support.npz"
    domains = OUT / "tumor" / name / "regions.npz"
    states = WORK / name / "profile_states.parquet"
    for p in (ids, tissue, domains, states):
        key = p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        require(pins[key] == sha(p), "Unverified layer " + p.name)
    with np.load(ids) as z:
        wall = z["ids"]
    with np.load(tissue) as z:
        support = z["main"]
    with np.load(domains) as z:
        region = z["main"]
    frame = pd.read_parquet(states).set_index("local_id", verify_integrity=True).sort_index()
    m = len(frame) + 1
    require(
        np.array_equal(frame.index, np.arange(1, m))
        and wall.shape == support.shape
        and plane["pitch"] == 4,
        "Grid alignment",
    )
    y, x = np.nonzero(support & (wall > 0))
    use = region[y // 25, x // 25].astype(bool)
    y, x = y[use], x[use]
    local_id = wall[y, x].astype("i8")
    ranks = local_id + m * frame.n_cells.to_numpy("i8")[local_id - 1]
    reduced = np.zeros((plane["height"], plane["width"]), dtype="i8")
    np.maximum.at(reduced, (y // 4, x // 4), ranks)
    packed = np.frombuffer(base64.b64decode(plane["rle"], validate=True), dtype="u1")
    decoded = np.repeat(packed >> 5, (packed & 31) + 1).reshape(reduced.shape)
    multi = reduced >= 2 * m
    require(
        np.array_equal(multi, decoded == 7) and np.array_equal(reduced > 0, decoded >= 6),
        "Multicell or singleton display mask",
    )
    columns = ["inside", "mural", "Aplnr", "CXCL", "Angpt2"]
    require(plane["bits"] == columns, "Overlay order")
    chosen = frame.loc[reduced[multi] % m, columns].to_numpy(dtype="i8") > 0
    chosen[~chosen[:, 0]] = False
    bits = chosen @ (1 << np.arange(5))
    actual = np.frombuffer(base64.b64decode(plane["states"], validate=True), dtype="u1")
    require(
        np.array_equal(bits, actual) and np.array_equal(chosen.sum(0), plane["counts"]),
        "Profile label for each 4 µm bin",
    )
    return {
        "multicell_pixels": len(bits),
        "blood_pixels": int(np.sum(reduced > 0)),
        "source_pixels": len(local_id),
        "marker_pixels": dict(zip(columns, chosen.sum(0).tolist(), strict=True)),
    }


def panel_checks(data, name, i, cache):
    view = data["views"][i]
    path = RESULTS / name
    tiles = table(path / "tiles.tsv")
    require(
        view["plane"] == readj(path / "pixels.json")
        and data["keys"] == list(tiles)
        and np.array_equal(tiles.to_numpy(), view["grid"])
        and view["sums"] == tiles.sum().to_dict(),
        "Atlas fields",
    )
    info = overlay(name, view["plane"], cache)
    bands = table(path / "bands.tsv")
    base = bands[bands["case"] == "base"].set_index(
        ["group", "marker", "unit", "band"], verify_integrity=True
    )
    for (title, group, marker, unit), v in zip(CATEGORIES, data["outcomes"], strict=True):
        a = base.loc[[(group, marker, unit, b) for b in BANDS]]
        require((v["label"], v["unit"]) == (title, unit), "Axis title")
        for k, col in [("num", "y"), ("den", "z"), ("values", "value")]:
            np.testing.assert_allclose(v[k][4 * i : 4 * i + 4], a[col].astype(float), rtol=1e-10)
    direct = table(path / "joint_replay.tsv").set_index(["case", "band"])
    original = table(path / "coincidence.tsv").set_index(["case", "band"])
    for v in data["joint"]:
        key = ("main", v["band"])
        r, c = direct.loc[key], original.loc[key]
        values = [
            r.full_D,
            r.eligible_D,
            r.balanced_D,
            r.retained,
            c.with_I,
            c.without_I,
            c.lo,
            c.hi,
            r.both,
            r.expect,
            r.ref_lo,
            r.ref_hi,
            r.N,
            r.variable,
        ]
        np.testing.assert_allclose(v["est"][i], np.asarray(values, float), rtol=1e-10)
    sites = table(path / "endothelial_sites.tsv").set_index(
        ["case", "gate", "marker", "outcome"], verify_integrity=True
    )
    for v in data["neighbors"]:
        for g in v["groups"]:
            r = sites.loc["main", g["key"], v["marker"], v["outcome"]]
            np.testing.assert_allclose(
                g["est"][i],
                np.asarray(
                    [r.delta, r.drop_min, r.drop_max, r.pairs, r.with_marker, r.without, r.n1, r.n0],
                    float,
                ),
                rtol=1e-10,
            )
    return {
        **info,
        "tiles": len(tiles),
        "band_values": len(CATEGORIES) * 4,
        "joint": len(data["joint"]),
        "neighborhoods": sum(len(v["groups"]) for v in data["neighbors"]),
    }


def compare_series(series):
    check = 0
    for i, name in enumerate(series["names"]):
        raw = table(RESULTS / "public" / (name + ".tsv")).set_index(
            ["case", "group", "marker", "band"], verify_integrity=True
        )
        for (title, g, marker, band), z in zip(COMPARATORS, series["conditions"], strict=True):
            require(z["title"] == title, "Public comparison title")
            for case, p in zip(["base", "strict"], z["cases"], strict=True):

                def level(b, case=case, g=g, marker=marker, raw=raw):
                    row = raw.loc[case, g, marker, b]
                    if marker == "frequency":
                        return 1000 * float(row.cells) / float(row.region_cells)
                    return 10000 * float(row["count"]) / float(row.shared_molecules)

                point = level("near") - level("outer") if band == "gradient" else level("region")
                require(
                    np.isclose(point, p["values"][i], rtol=1e-10, atol=1e-10),
                    "Public RNA rate " + name + " " + title,
                )
                check += 1
    return check


def compare_downloads(data):
    require(
        set(data) == {"contrasts", "genes", "local", "size", "joint", "markers", "density", "optical"},
        "Downloads",
    )
    result = {}
    for k, record in data.items():
        blob = base64.b64decode(record["b64"], validate=True)
        digest = hashlib.sha256(blob).hexdigest()
        got = table(io.BytesIO(blob))
        require(
            record["sha"] == digest
            and record["bytes"] == len(blob)
            and record["rows"] == len(got)
            and not re.search(rb"(?:cell_id|profile_id|barcode|/data/home|/share/crsp)", blob),
            "Unsafe or broken download",
        )
        result[k] = {"rows": len(got), "sha256": digest}
        if k in ("genes", "contrasts", "density", "optical"):
            path = RESULTS / ("distance_genes.tsv" if k == "genes" else k + ".tsv")
            require(blob == path.read_bytes(), "Tabular bytes")
            continue
        if k == "local":
            raw = table(RESULTS / "local.tsv")
            expected = raw[
                (raw["case"] == "primary") | ((raw.marker == "division") & (raw.unit == "pct"))
            ]
        elif k == "size":
            raw = table(RESULTS / "size.tsv")
            expected = raw[raw["case"].isin(["base", "strict"]) & raw.unit.isin(["per1000", "per10k"])]
        elif k == "joint":
            expected = pd.concat(
                [
                    table(RESULTS / name / "joint_replay.tsv").assign(section=side)
                    for name, side in zip(SAMPLES, SIDES, strict=True)
                ]
            )
        else:
            records = []
            for name, side in zip(SAMPLES, SIDES, strict=True):
                for label, file in [
                    ("profiles", "profile_pairs"),
                    ("adjusted_profiles", "background"),
                    ("index_cells", "endothelial_sites"),
                ]:
                    f = table(RESULTS / name / (file + ".tsv"))
                    if "gate" not in f:
                        f["gate"] = "base"
                    if "band" not in f:
                        f["band"] = "near"
                    keep = f.outcome.isin(
                        [
                            "division",
                            "IFN",
                            "joint",
                            "division_RNA",
                            "mitosis_RNA",
                            "gamma_RNA",
                            "local_IFN",
                        ]
                    ) & f.marker.isin(["CXCL", "Aplnr", "mural"])
                    if label == "adjusted_profiles":
                        keep &= f["case"].isin(
                            ["base", "other", "small", "held", "ifn", "int_ifn", "all_three"]
                        )
                    records.append(f[keep].assign(section=side, comparison=label))
            expected = pd.concat(records)
        expected = expected[got.columns].reset_index(drop=True)
        require(len(got) == len(expected), "Filtered table length")
        for c in got:
            try:
                numeric = [
                    pd.to_numeric(x[c].replace("", np.nan), errors="raise").to_numpy(float)
                    for x in [got, expected]
                ]
            except (ValueError, TypeError):
                require(np.array_equal(got[c], expected[c]), "Export text " + k + " " + c)
            else:
                np.testing.assert_allclose(
                    *numeric, rtol=1e-10, atol=1e-11, equal_nan=True, err_msg=k + " " + c
                )
    return result


def verify_visuals(data):
    t = table(RESULTS / "density.tsv")
    t = t[(t.width == 800) & (t.offset == 0)].set_index(
        ["metric", "band", "side"], verify_integrity=True
    )
    for item in data["area"]:
        for band, values in zip(["all", *BANDS], item["values"], strict=True):
            y = t.loc[[(item["metric"], band, s) for s in ["S", "R", "R-S"]], ["estimate", "lo", "hi"]]
            np.testing.assert_allclose(y.to_numpy().reshape(-1), values)
    count = 0
    for name, views in zip(SAMPLES, data["stains"], strict=True):
        require(views == readj(RESULTS / name / "stain_views.json")["views"], "Decoded views")
        count += sum(len(v["channels"]) for v in views)
    require(count == 48, "Unreviewed image fields")
    return count


def checks(data):
    cache = {}
    for key, prefix in [("version", ""), ("follow", "coincidence_"), ("image", "stain_")]:
        path = RESULTS / (prefix + "verification.json")
        audit = WORK / (prefix + "audit.json")
        source = readj(path)
        require(
            data[key] == sha(path)
            and source["status"] == "verified"
            and source["restricted_audit_sha256"] == sha(audit),
            "Study pin",
        )
        cache.update(readj(audit)["cache"])
        for table_name, digest in source["files"].items():
            require(sha(table_name) == digest, "Changed table " + table_name)
    return {
        "version": data["version"],
        "follow": data["follow"],
        "image": data["image"],
        "images": verify_visuals(data),
        "sections": {
            side: panel_checks(data, n, i, cache)
            for i, (n, side) in enumerate(zip(SAMPLES, SIDES, strict=True))
        },
        "series_values": compare_series(data["series"]),
        "exports": compare_downloads(data["downloads"]),
    }


def run():
    standalone, s = read_page("yummer", "yummer_")
    full, f = read_page("index", "")
    require(full == standalone, "Different mouse chapter data")
    results = checks(full)
    receipt = {
        "status": "verified",
        "job": os.getenv("SLURM_JOB_ID"),
        "pages": {"index": f, "yummer": s},
        "script": sha(__file__),
        **results,
    }
    writej(REC / "perivascular.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run()
