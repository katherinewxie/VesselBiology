"""Post hoc local context sensitivity with no 200 µm outcome window edges.

Each supported pixel and each profile anchor contributes once. Circular neighborhoods
overlap for estimating the matching covariates only. Never count them as replicates.
"""

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from arborst.common import require, tsv, writej

from .balance import CONTEXT, DENSITY, continuous
from .core import OUT, ROOT, SAMPLES, hashes, private
from .tiles import anatomy, by_pixel, prediction


def moving_sum(image, disk):
    return np.maximum(0, np.rint(fftconvolve(image, disk, mode="same")))


def local(a, w, pitch=10):
    shape = tuple((np.array(a.mask.shape) + pitch - 1) // pitch)

    def pixels(img):
        return by_pixel(img, pitch, 0).reshape(shape)

    def counts(pos, values=None):
        ix, iy = np.floor((pos - a.grid.origin) / pitch).astype(int).T
        return np.bincount(iy * shape[1] + ix, weights=values, minlength=np.prod(shape)).reshape(shape)

    area = pixels(a.mask)
    wall = pixels(w.ids > 0)
    multi = pixels(np.r_[False, w.table.n_cells.to_numpy() >= 2][w.ids])
    pos = w.table[["anchor_x_um", "anchor_y_um"]].to_numpy()
    obj = counts(pos)
    n_multi = counts(pos, (w.table.n_cells >= 2).to_numpy(float))
    keep = area > 0
    require(wall.sum() == w.receipt["wall_um2"] and obj[keep].sum() == len(w.table), "Grid integration")
    d = pd.DataFrame(
        {
            "area": area[keep],
            "wall": wall[keep],
            "multi_wall": multi[keep],
            "profiles": obj[keep],
            "multi": n_multi[keep],
        }
    )
    d["sample"] = a.name
    d["edge_um"] = pixels(a.edge * a.mask)[keep] / d.area
    d["width_um"] = pitch
    pos = a.cells[["x_um", "y_um"]].to_numpy()
    ct = counts(pos)
    imm = counts(pos, a.cells.immune.to_numpy(float))
    matrix = counts(pos, a.cells.matrix.to_numpy(float))
    for r in (50, 100, 150, 200):
        s = r // pitch
        y, x = np.ogrid[-s : s + 1, -s : s + 1]
        disk = (x * x + y * y <= s * s).astype(float)
        local_area = moving_sum(area, disk)[keep]
        total = moving_sum(ct, disk)[keep]
        res = d.copy()
        res["cell_mm2"] = total * 1e6 / local_area
        res["immune"] = moving_sum(imm, disk)[keep] / np.maximum(1, total)
        res["matrix"] = moving_sum(matrix, disk)[keep] / np.maximum(1, total)
        res["eligible"] = (local_area >= 0.60 * disk.sum() * pitch**2) & (total >= 1)
        yield r, res


def summarize(frames, cols):
    if cols:
        ws = continuous(frames, cols)
    else:
        ws = [d.area.to_numpy() * d.eligible.to_numpy() for d in frames]
    if ws is None:
        return None
    values = []
    for d, w in zip(frames, ws, strict=True):
        vals = {}
        for col in ("wall", "multi_wall", "profiles", "multi"):
            vals[col] = float(np.average(d[col] / d.area, weights=w) * (100 if "wall" in col else 1e6))
        for col in DENSITY:
            vals[col] = float(np.average(d[col], weights=w))
        vals["eligible_mm2"] = float(d.area[d.eligible].sum() * 1e-6)
        vals["equivalent_mm2"] = float(w.sum() ** 2 / ((w * w) / d.area.to_numpy()).sum() * 1e-6)
        values.append(vals)
    require(
        all(np.isclose(values[0][k], values[1][k], atol=1e-7) for k in cols),
        "Circular neighborhoods unbalanced",
    )
    return values


def run():
    private(OUT)
    rows = []
    for pitch in [10, 5]:
        tables = []
        for sample in SAMPLES:
            a = anatomy(sample)
            tables.append(dict(local(a, prediction(a, distances=False), pitch)))
            del a
        for r in tables[0]:
            frames = [t[r] for t in tables]
            for tag, cols in [("eligible", []), ("context", CONTEXT), ("density", DENSITY)]:
                values = summarize(frames, cols)
                record = {"step": pitch, "radius": r, "design": tag, "supported": values is not None}
                if values is not None:
                    for side, item in zip(["s", "r"], values, strict=True):
                        record.update({side + "_" + k: v for k, v in item.items()})
                    record["delta"] = values[1]["wall"] - values[0]["wall"]
                    record["profile_delta"] = values[1]["profiles"] - values[0]["profiles"]
                rows.append(record)
        del frames, tables
    tab = pd.DataFrame(rows)
    print(
        tab[
            [
                "step",
                "radius",
                "design",
                "s_wall",
                "r_wall",
                "delta",
                "profile_delta",
                "s_equivalent_mm2",
                "r_equivalent_mm2",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    tsv(tab, OUT / "circles.tsv")
    writej(
        OUT / "circles.json",
        {
            "code": hashes(ROOT, ["yummer/circles.py", "yummer/tiles.py", "yummer/balance.py"]),
            "files": hashes(OUT, ["circles.tsv"] + [f"{name}/base/receipt.json" for name in SAMPLES]),
        },
    )


if __name__ == "__main__":
    run()
