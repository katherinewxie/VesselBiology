"""Check spatial concentration, depth selection and distance-by-section contrasts."""

import numpy as np
import pandas as pd

from arborst.common import require, tsv

from ...core import SAMPLES
from ...response.base import finish, previous, rowsums
from ...tumor.domains import STEP
from .base import HERE, READS, SAVE, TARGETS, WORK, depth_strata, groups, stage
from .profiles import TESTED

OUTCOMES = [
    "mural_anchor",
    "channel_pair",
    "contractility",
    "Pdgfrb",
    "Cspg4",
    "collagen_I",
    "collagen_VI",
    "Postn",
    "Thbs2",
    "Tnc",
    "Lox",
    "Fn1",
    "Fap",
    "basement",
    "Cxcl12",
    "IFN",
    "chemokines",
    "Tgfb1",
    "Ccl2",
    "Ccl7",
    "Cxcl9",
    "Cxcl10",
    "Grem1",
    "Angpt1",
    "Pdgfb",
    "reactive_ECM",
    "division",
]
POOLS = ["all", "eligible", "mural", "fibro", "fibro_only", "clean_fibro", "tumor", "contractile"]
BANDS = ["all", "immediate", "near", "outer"]
WIDTHS = [400, 800, 1200]


def obtain(name):
    c, y = stage(name)
    previous(WORK / name / "profile.json")
    p = pd.read_parquet(WORK / name / "profiles.parquet")
    p = p[(p.radius_um == 10) & ~p.exclusive & (p.n_cells >= 2)].reset_index(drop=True)
    tiles = pd.read_parquet(WORK / name / "tiles.parquet")
    keep = c.region.to_numpy()
    cols = pd.Index(READS).get_indexer(OUTCOMES)
    require(min(cols) >= 0, "Unknown outcome")
    return c[keep].reset_index(drop=True), y[keep][:, cols].astype("i8"), p, tiles


def omissions(numerators, denominators, keys, scale, **labels):
    """One grid has one row per block. Remove the entire relevant contribution of each block."""
    nums = np.asarray(numerators, dtype=float)
    den = np.broadcast_to(np.array(denominators, dtype=float).reshape(-1, 1), nums.shape)
    require(
        len(nums) > 0 and (nums >= 0).all() and (den >= 0).all(),
        "Nonnegative numerators and denominators required",
    )
    rows = []
    for j, k in enumerate(keys):
        a, b = nums[:, j], den[:, j]
        n, d = a.sum(), b.sum()
        ratio = scale * n / d if d else None
        ok = (d > b) & (b > 0)
        if ratio is None:
            continue
        drop = scale * (n - a[ok]) / (d - b[ok])
        rows.append(
            dict(
                **labels,
                marker=k,
                numerator=int(n),
                denominator=int(d),
                estimate=ratio,
                blocks=int(np.count_nonzero(b)),
                positive=int(np.count_nonzero(a)),
                omit_low=float(drop.min()) if len(drop) else None,
                omit_high=float(drop.max()) if len(drop) else None,
            )
        )
    return rows


def spatial(name, c, y, p, tiles):
    """Rebin exact pixel areas. A profile follows its anchor and the support call is held fixed."""

    def key(y, x):
        return ((np.asarray(y, dtype=int) + oy) // width) * 100000 + (
            np.asarray(x, dtype=int) + ox
        ) // width

    area_cols = ["near", "mid", "outer", "far"]
    pick = groups(c.wall_um.to_numpy())
    depth = c.depth.to_numpy()
    array = c[TARGETS].to_numpy(dtype=np.int64)
    profiles = (p[TESTED].to_numpy() > 0).astype("i8")
    rows = []
    for width in WIDTHS:
        for ox, oy in [(0, 0), (width // 2, 0), (0, width // 2), (width // 2, width // 2)]:
            info = {"sample": name, "width": width, "ox": ox, "oy": oy}
            akey, area = rowsums(tiles[area_cols].to_numpy(), key(tiles.row * STEP, tiles.col * STEP))
            ckey = key(c.y_um, c.x_um)
            pk = key(p.anchor_y_um, p.anchor_x_um)
            _, ps = rowsums(np.column_stack((np.ones(len(p), dtype=int), profiles)), pk)
            rows.extend(
                omissions(
                    ps[:, 1:],
                    ps[:, 0],
                    TESTED,
                    100,
                    **info,
                    kind="profile_pct",
                    band="immediate",
                    pool="multi",
                )
            )
            for band in BANDS:
                use = pick[band]
                if band != "immediate":
                    ix, counts = rowsums(array[use], ckey[use])
                    slots = pd.Index(akey).get_indexer(ix)
                    require(min(slots) >= 0, "Centroid outside supported block")
                    numer = np.zeros((len(akey), array.shape[1]), dtype=np.int64)
                    numer[slots] = counts
                    denom = area.sum(1) if band == "all" else area[:, area_cols.index(band)]
                    require((numer[denom == 0] == 0).all(), "Missing block area")
                    rows.extend(
                        omissions(
                            numer, denom, TARGETS, 1e6, **info, kind="density", band=band, pool="region"
                        )
                    )
                for group in POOLS:
                    sel = use & c[group].to_numpy()
                    if not sel.any():
                        continue
                    _, rna = rowsums(np.column_stack((depth[sel], y[sel])), ckey[sel])
                    rows.extend(
                        omissions(
                            rna[:, 1:],
                            rna[:, 0],
                            OUTCOMES,
                            1e4,
                            **info,
                            kind="rate",
                            band=band,
                            pool=group,
                        )
                    )
    return pd.DataFrame(rows)


def strata(c, depth, area=False, width=0, shift=0):
    z = depth_strata(depth).astype("i8")
    if area:
        z = 100 * z + np.digitize(c.area_um2.to_numpy(), [30, 45, 60, 75, 90, 120, 160, 220])
    if width:
        col = (c.x_um.to_numpy().astype(int) + shift) // width
        row = (c.y_um.to_numpy().astype(int) + shift) // width
        z = 10000 * (row * 100000 + col) + z
    return z


def pool(values, denom, z, sel):
    if not sel.any():
        return None
    x = np.column_stack([np.ones(int(sel.sum()), dtype=np.int64), denom[sel], values[sel]])
    k, d = rowsums(x, z[sel])
    return pd.DataFrame(d, index=k)


def compare(a, b, threshold, scale, keys, **labels):
    if a is None or b is None:
        return []
    common = a.index.intersection(b.index)
    x, y = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    keep = (x[:, 0] >= threshold) & (y[:, 0] >= threshold) & (x[:, 1] > 0) & (y[:, 1] > 0)
    if not keep.any():
        return []
    x, y = x[keep], y[keep]
    mass = 1 / (1 / x[:, 0] + 1 / y[:, 0])
    w = mass / mass.sum()
    vx = w @ (scale * x[:, 2:] / x[:, 1, None])
    vy = w @ (scale * y[:, 2:] / y[:, 1, None])
    base = dict(
        **labels,
        bins=len(w),
        a_all=int(a[0].sum()),
        b_all=int(b[0].sum()),
        a_n=int(x[:, 0].sum()),
        b_n=int(y[:, 0].sum()),
        a_eff=1 / np.sum(w**2 / x[:, 0]),
        b_eff=1 / np.sum(w**2 / y[:, 0]),
        a_mean=w @ (x[:, 1] / x[:, 0]),
        b_mean=w @ (y[:, 1] / y[:, 0]),
    )
    return [dict(**base, marker=k, a=vx[j], b=vy[j], delta=vy[j] - vx[j]) for j, k in enumerate(keys)]


def local_tables(name, c, y):
    bins = {}
    rows = []
    depth = c.depth.to_numpy()
    bands = groups(c.wall_um.to_numpy())
    selected = c[TARGETS].to_numpy(dtype=np.int64)
    ones = np.ones(len(c), dtype=np.int64)
    designs = [
        (0, False, 0),
        (0, True, 0),
        (200, False, 0),
        (200, False, 100),
        (200, True, 0),
        (400, False, 0),
        (800, False, 0),
    ]
    for width, size, shift in designs:
        z = strata(c, depth, size, width, shift)
        for target in ["percentage", *POOLS]:
            pct = target == "percentage"
            values, denom, keys, scale = (
                (selected, ones, TARGETS, 100) if pct else (y, depth, OUTCOMES, 1e4)
            )
            pool_name = "eligible" if pct else target
            eligible = c[pool_name].to_numpy()
            kind = "gate_pct" if pct else "rate"
            buckets = {b: pool(values, denom, z, eligible & bands[b]) for b in BANDS}
            if width:
                for band in ["near", "immediate"]:
                    rows += compare(
                        buckets[band],
                        buckets["outer"],
                        1,
                        scale,
                        keys,
                        sample=name,
                        contrast="local",
                        band=band,
                        pool=pool_name,
                        kind=kind,
                        width=width,
                        size=size,
                        shift=shift,
                    )
            else:
                for band, d in buckets.items():
                    bins[size, band, pool_name, kind] = d
    return bins, rows


def run():
    blocks = []
    rows = []
    bins = []
    for name in SAMPLES:
        c, y, p, t = obtain(name)
        blocks.append(spatial(name, c, y, p, t))
        table, local = local_tables(name, c, y)
        rows.extend(local)
        bins.append(table)
    a, b = bins
    for key in a:
        size, band, group, kind = key
        scale, keys = (100, TARGETS) if kind == "gate_pct" else (1e4, OUTCOMES)
        rows += compare(
            a[key],
            b[key],
            3,
            scale,
            keys,
            sample="both",
            contrast="section",
            band=band,
            pool=group,
            kind=kind,
            width=0,
            size=size,
            shift=0,
        )
    full = pd.concat(blocks, ignore_index=True)
    adjusted = pd.DataFrame(rows)
    tsv(full, SAVE / "omissions.tsv")
    tsv(adjusted, SAVE / "adjusted.tsv")
    finish(
        WORK / "robust.json",
        [SAVE / "omissions.tsv", SAVE / "adjusted.tsv"],
        [
            HERE / "robust.py",
            HERE / "base.py",
            HERE / "profiles.py",
            HERE / "plan.json",
            HERE / "challenge.json",
            *(WORK / k / f for k in SAMPLES for f in ["measured.json", "profile.json"]),
        ],
    )
    print(
        full.query("kind=='profile_pct' and marker=='mural'")
        .groupby("sample")[["omit_low", "omit_high"]]
        .agg(["min", "max"])
    )
    print(
        adjusted.query(
            "kind=='gate_pct' and marker in ('mural','channel','fibro','contractile') and width in (0,200) and shift==0 and band=='near'"
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
