"""Compare mixed αSMA/vimentin and other focus channels around fixed blood walls."""

import base64
import io

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import rankdata

from arborst.common import readj, require, sha, tsv, writej

from ..core import CACHE, OUT, ROOT
from ..response.base import check
from ..tumor.domains import expand
from .base import HERE, RESULTS, WORK, bands, fields, sample, save
from .focus import LABELS, P

NAMES = ["core", "rim", "inner", "gap", "outer", "far", "rest"]
WINDOW = 144


def read_focus(name, ch):
    p = WORK / name / f"focus_{ch}.json"
    rec = readj(p)
    require(
        rec["status"] == "verified"
        and rec["study"] == P["study"]
        and rec["sample"] == name
        and rec["label"] == ch
        and rec["test_pixels"] == 6144,
        "Stain provenance",
    )
    check(rec["inputs"])
    check(rec["cache"])
    return p, rec


def bin_wall(dist):
    # core, (0,2], (2,10], (10,15], (15,25], (25,50] and remaining.
    return np.searchsorted([0, 2, 10, 15, 25, 50], dist).astype("u1")


def geometry(name):
    cache = [
        CACHE / name / "support.npz",
        OUT / "tumor" / name / "regions.npz",
        OUT / name / "base/maps.npz",
        WORK / name / "profile_states.parquet",
        WORK / "mural" / name / "cells.parquet",
    ]
    before = readj(RESULTS / "verification.json")
    primary = WORK / "audit.json"
    require(sha(primary) == before["restricted_audit_sha256"], "Anchor receipt")
    check({k: readj(primary)["cache"][k] for k in [p.relative_to(ROOT).as_posix() for p in cache]})
    with np.load(cache[0]) as z:
        tissue = z["main"]
    with np.load(cache[1]) as z:
        region = expand(z["main"], tissue)
    with np.load(cache[2]) as z:
        wall = z["ids"]
    ledger = pd.read_parquet(cache[3]).sort_values("local_id").reset_index(drop=True)
    cells = pd.read_parquet(cache[4])
    require(
        np.array_equal(ledger.local_id, np.arange(1, len(ledger) + 1)) and region.shape == wall.shape,
        "Profile order",
    )
    dist, ix = ndi.distance_transform_edt(wall == 0, return_indices=True)
    nearest = wall[tuple(ix)].astype("i4") - 1
    del ix
    groups = bin_wall(dist)
    y, x = np.where(region)
    calc = np.bincount(bands(dist[y, x]), minlength=4)
    require(
        np.array_equal(calc, readj(RESULTS / name / "recount.json")["area"]) and nearest.min() == 0,
        "Tissue support",
    )
    pairs = nearest[y, x] * len(NAMES) + groups[y, x]
    area = np.bincount(pairs, minlength=len(ledger) * len(NAMES)).reshape(-1, len(NAMES))
    f = ledger[
        [
            "local_id",
            "profile_id",
            "anchor_x_um",
            "anchor_y_um",
            "n_cells",
            "area_um2",
            "mural",
            "clean_mural",
            "Aplnr",
            "CXCL",
            "inside",
        ]
    ].copy()
    f["block"] = fields(f.anchor_x_um, f.anchor_y_um, 800)
    for j, k in enumerate(NAMES):
        f[k + "_area"] = area[:, j]
    f["eligible"] = f.inside & (f.n_cells >= 2) & (f.inner_area >= 100) & (f.outer_area >= 100)
    require(f.eligible.sum() > 0, "Annular support")
    return cache + [primary], region, nearest, groups, pairs, f, cells, dist


def encode(a):
    data = io.BytesIO()
    Image.fromarray(a.astype("u1")).save(data, format="PNG", compress_level=8)
    return base64.b64encode(data.getvalue()).decode("ascii")


def square(t):
    x, y = int(t.anchor_x_um) - WINDOW // 2, int(t.anchor_y_um) - WINDOW // 2
    return (slice(y, y + WINDOW), slice(x, x + WINDOW))


def choose(f, region):
    # No optical measurements enter selection. Keep an area-median small profile,
    # then favor spatially separated examples in each mural category.
    good = f[f.eligible & f.n_cells.isin([2, 3])].copy()
    center = good.area_um2.median()
    good["cost"] = np.abs(np.log(good.area_um2 / center))
    selected = []
    for pos in [True, False] * 3:
        subset = good[(good.mural > 0) == pos].sort_values(["cost", "local_id"])
        for row in subset.itertuples():
            cut = region[square(row)]
            if cut.shape != (WINDOW, WINDOW) or cut.mean() < 0.90:
                continue
            if all(
                max(abs(row.anchor_x_um - t.anchor_x_um), abs(row.anchor_y_um - t.anchor_y_um)) >= WINDOW
                for t in selected
            ):
                selected.append(row)
                break
    require(
        len(selected) == 6 and [bool(t.mural) for t in selected] == [True, False] * 3,
        "Limited vignette support",
    )
    return selected


def mask(t, near, bin_index, region):
    crop = square(t)
    m = region[crop].astype("u1")
    ix = (near[crop] == t.local_id - 1) & m.astype(bool)
    b = bin_index[crop]
    m[b == 0] = 2
    for j, k in [(0, 3), (2, 4), (4, 5)]:
        m[ix & (b == j)] = k
    require(all((m == j).any() for j in [3, 4, 5]), "Missing focused band")
    return m


def percent(v):
    return ((rankdata(v) - 0.5) * (100 / len(v))).astype("f4")


def values(pairs, arr, length):
    return np.bincount(pairs, weights=arr, minlength=length * len(NAMES)).reshape(length, len(NAMES))


def summarize(pairs, a, den, size):
    count = values(pairs, a, size)
    return np.divide(count, den, out=np.full_like(count, np.nan), where=den > 0)


def compare_cells(c, region, dist, tone, ch):
    y, x = c.y_um.to_numpy(int), c.x_um.to_numpy(int)
    local = region[y, x]
    d = dist[y, x]
    density = ndi.uniform_filter(region.astype("f4"), size=5)[y, x]
    val = ndi.uniform_filter(np.nan_to_num(tone), size=5)[y, x] / np.maximum(density, 0.001)
    out = []
    for name in ("mural", "clean_mural", "fibro_only", "blood", "myeloid", "tumor", "eligible"):
        use = local & c[name].to_numpy(bool)
        for band, zone in [("all", d >= 0), ("near", d <= 10), ("outer", (d > 15) & (d <= 25))]:
            keep = use & zone
            if keep.sum():
                out.append(
                    {
                        "channel": ch,
                        "group": name,
                        "band": band,
                        "n": int(keep.sum()),
                        "mean": val[keep].mean(),
                        "median": np.median(val[keep]),
                    }
                )
    return out


def shifted(zone, closest, rank, f):
    # Same eligible sites and target pixels for every translation. Only sample
    # ranks at locations that remain inside the region for all 8 translations.
    points = np.where(np.isin(zone, [2, 4]) & np.isfinite(rank) & f.eligible.to_numpy()[closest])
    y, x = points
    y = y.astype(int)
    x = x.astype(int)
    use = (y >= 100) & (x >= 100) & (y + 100 < rank.shape[0]) & (x + 100 < rank.shape[1])
    y, x = y[use], x[use]
    offsets = [(0, 0)] + [
        (r * j, r * k) for r in (50, 100) for j, k in [(1, 0), (0, 1), (-1, 0), (0, -1)]
    ]
    keep = np.logical_and.reduce([np.isfinite(rank[y + j, x + k]) for j, k in offsets])
    y, x = y[keep], x[keep]
    pairs = 2 * closest[y, x] + (zone[y, x] == 4)
    count = np.bincount(pairs, minlength=2 * len(f)).reshape(-1, 2)
    eligible = (count.min(1) >= 100) & f.eligible
    require(eligible.sum() > 5, "Shift support")
    ans = []
    for j, k in offsets:
        agg = np.bincount(pairs, weights=rank[y + j, x + k], minlength=2 * len(f)).reshape(-1, 2)
        mean = agg[eligible] / count[eligible]
        gap = mean[:, 0] - mean[:, 1]
        ans.append(
            {
                "dy": j,
                "dx": k,
                "profiles": int(eligible.sum()),
                "inner": mean[:, 0].mean(),
                "outer": mean[:, 1].mean(),
                "gap": gap.mean(),
            }
        )
    return ans


def process(name):
    cache, region, near, groups, pair, f, c, dist = geometry(name)
    src = [
        HERE / "stains.json",
        HERE / "focus.py",
        HERE.parent / "tumor/domains.py",
        RESULTS / "verification.json",
        RESULTS / "coincidence_verification.json",
    ]
    selected = choose(f, region)
    selected_path = WORK / name / "optical_anchors.tsv"
    tsv(f.loc[[r.Index for r in selected]], selected_path)
    cache.append(selected_path)
    examples = [
        {
            "mural": bool(t.mural),
            "area": int(t.area_um2),
            "sources": int(t.n_cells),
            "layer": encode(mask(t, near, groups, region)),
            "channels": {},
        }
        for t in selected
    ]
    y, x = np.where(region)
    loc, loc_idx = np.unique(fields(x, y), return_inverse=True)
    loc_idx = loc_idx.ravel()
    tab = pd.DataFrame({"field": loc, "area": np.bincount(loc_idx)})
    require(tab.area.sum() == len(y), "Coverage")
    records = []
    shifts = []
    stats = {}
    source_id = None
    counts = f[[k + "_area" for k in NAMES]].to_numpy()
    audits = {}
    for ch in LABELS:
        probe, r = read_focus(name, ch)
        if source_id is None:
            source_id = r["uuids"]
        require(r["uuids"] == source_id, "OME set differs")
        cache.extend([probe, *[ROOT / k for k in r["cache"]]])
        image = probe.with_suffix(".npz")
        with np.load(image) as z:
            intensity = z["native"]
            reduced = z["coarse"]
        require(intensity.shape == region.shape == reduced.shape, "Grid identity")
        sample_rank = percent(intensity[y, x])
        q = np.quantile(intensity[y, x], [0.01, 0.5, 0.90, 0.998])
        require(q[3] > q[1] > q[0] and np.isclose(sample_rank.mean(dtype="f8"), 50), "Stain range")
        stats[ch] = {
            "p01": q[0],
            "p50": q[1],
            "p90": q[2],
            "p998": q[3],
            "source": r["image_sha256"],
            "job": r["job"],
            "native_checks": r["test_pixels"],
        }
        tab[ch] = np.bincount(loc_idx, weights=sample_rank) / tab.area
        backup = percent(reduced[y, x])
        stats[ch]["rank_correlation"] = float(np.corrcoef(sample_rank, backup)[0, 1])
        for tag, a in [
            ("rank", sample_rank),
            ("coarse", backup),
            ("bright", 100.0 * (intensity[y, x] >= q[2])),
            ("intensity", 100.0 * intensity[y, x] / q[1]),
        ]:
            means = summarize(pair, a, counts, len(f))
            if tag == "rank":
                for j, k in enumerate(NAMES[:-1]):
                    audits[ch + "_" + k] = means[:, j]
            audits[ch + "_" + tag] = means[:, 2] - means[:, 4]
        if ch == "mixed":
            for cutoff in [0, 5]:
                take = np.where((dist[y, x] > cutoff) & (dist[y, x] <= 10))[0]
                key = near[y[take], x[take]]
                area = np.bincount(key, minlength=len(f))
                total = np.bincount(key, weights=sample_rank[take], minlength=len(f))
                audits["mixed_from" + str(cutoff)] = (
                    np.divide(total, area, out=np.full_like(total, np.nan), where=area > 0)
                    - audits["mixed_outer"]
                )
        grid = np.full(region.shape, np.nan, dtype="f4")
        grid[y, x] = sample_rank
        records.extend(compare_cells(c, region, dist, grid, ch))
        shifts.extend([dict(channel=ch, **row) for row in shifted(groups, near, grid, f)])
        for row, ex in zip(selected, examples, strict=True):
            image_crop = intensity[square(row)]
            view = np.rint(255 * np.sqrt(np.clip((image_crop - q[0]) / (q[3] - q[0]), 0, 1))).astype(
                "u1"
            )
            ex["channels"][ch] = encode(view)
            ex[ch] = [float(audits[ch + "_" + k][row.Index]) for k in ["inner", "outer"]]
        print(ch, q, stats[ch]["rank_correlation"], flush=True)
        del grid, reduced, intensity, backup, sample_rank
    f = pd.concat([f, pd.DataFrame(audits)], axis=1)
    for row in selected:
        require(bool(f.eligible.iloc[row.Index]), "Ineligible anchor")
    local = WORK / name / "optical.parquet"
    f.to_parquet(local, index=False)
    field = WORK / name / "stain_fields.tsv"
    tsv(tab, field)
    folder = RESULTS / name
    files = [folder / k for k in ["stain_views.json", "stain_cells.tsv", "stain_shifts.tsv"]]
    writej(files[0], {"width": WINDOW, "stats": stats, "views": examples})
    tsv(pd.DataFrame(records), files[1])
    tsv(pd.DataFrame(shifts), files[2])
    active = f[f.eligible]
    print(name, len(active), "of", sum(f.inside & (f.n_cells >= 2)), "supported")
    print(
        active.groupby(active.mural > 0)[
            ["mixed_inner", "mixed_outer", "mixed_rank", "dapi_rank", "boundary_rank", "ribosomal_rank"]
        ]
        .mean()
        .to_string()
    )
    save(
        "stains",
        files,
        src,
        name,
        [*cache, local, field],
        stats=stats,
        profiles=len(active),
        support=int(region.sum()),
    )


if __name__ == "__main__":
    process(sample())
