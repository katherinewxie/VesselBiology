"""Derive group counts, per-gene totals and spatial sensitivity ledgers from raw coordinates."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import ROOT, SAMPLES, check, hashes, private, task
from ...tumor.domains import STEP, A, read_masks
from . import HERE, MODES, RAW_CACHE, RESULTS

PLAN = readj(HERE / "plan.json")
SPOTS = PLAN["spot_analysis"]
MODULES = PLAN["modules"]
SYMBOLS = sorted(set(PLAN["singles"]).union(*MODULES.values()))
GROUPS = {**MODULES, **{gene: [gene] for gene in SYMBOLS}}
POSITION = ["y", "x", "area", "genic"]
COLUMNS = [*POSITION, *GROUPS]
require(MODULES["tumor12"] == A and len(GROUPS) == len(MODULES) + len(SYMBOLS), "Marker sets")


def ratio(top, bottom):
    return float(top / bottom) if bottom > 0 else None


def fold(a, b):
    return ratio(b, a)


def offsets(width):
    return list(product([0, width // 2], repeat=2)) if width > STEP else [(0, 0)]


def grouped(frame, width, oy=0, ox=0):
    """Join adjoining 25 µm squares on a single grid, keeping the actual area of every part."""
    require(width % STEP == oy % STEP == ox % STEP == 0, "Width and origin")
    if width == STEP:
        return frame
    keys = ((frame[["y", "x"]].to_numpy() + [oy, ox]) // width) * width - [oy, ox]
    groups, code = np.unique(keys, axis=0, return_inverse=True)
    data = frame.iloc[:, 2:].to_numpy(dtype="i8")
    totals = np.zeros((len(groups), data.shape[1]), dtype="i8")
    np.add.at(totals, code.ravel(), data)
    require(np.array_equal(totals.sum(axis=0), data.sum(axis=0)), "Tile cardinality")
    require(np.all((totals[:, 0] > 0) & (totals[:, 0] <= width**2)), "Tile coverage")
    return pd.DataFrame(np.column_stack((groups, totals)), columns=frame.columns)


@dataclass
class Coordinates:
    name: str
    path: object
    genes: pd.Index
    grid: dict
    masks: dict
    record: dict

    @classmethod
    def get(cls, name):
        path = RAW_CACHE / name
        record = readj(path / "receipt.json")
        require(
            record["sample"] == name and record["gene_count"] == 5006 and record["step_um"] == STEP,
            "Raw tile record",
        )
        check(ROOT, record["source"])
        check(ROOT, record["code"])
        check(path, record["files"])
        with np.load(path / "grid.npz") as data:
            grid = dict(data)
        genes = pd.Index(grid["genes"])
        require(genes.is_unique and set(SYMBOLS) <= set(genes), "Missing gene")
        masks = {k: v[grid["y"], grid["x"]] for k, v in read_masks(name).items()}
        require(masks["whole"].all() and masks["main"].any(), "Tissue missing")
        return cls(name, path, genes, grid, masks, record)

    def load(self, mode):
        with np.load(self.path / f"{mode}.npz") as cache:
            m = cache["counts"]
        require(
            m.shape == (len(self.grid["area"]), len(self.genes))
            and m.sum() == self.record["bin_counts"][mode],
            "Input tile counts",
        )
        return m

    def frame(self, m):
        position = [self.grid[k] * STEP for k in ("y", "x")]
        labels = {k: m[:, self.genes.get_loc(k)] for k in SYMBOLS}
        mods = [sum(labels[k].astype("i8") for k in g) for g in MODULES.values()]
        arrays = [*position, self.grid["area"], m.sum(axis=1, dtype="i8"), *mods, *labels.values()]
        return pd.DataFrame(np.column_stack(arrays), columns=COLUMNS)

    def sums(self, m):
        """Sum all panel genes inside the primary mask."""
        return m[self.masks["main"]].sum(axis=0, dtype="i8")

    def totals(self):
        q20 = self.load("Q20")
        all_counts = pd.DataFrame({"gene": self.genes})
        rows = []
        metadata = []
        for mode in [*MODES, "unassigned"]:
            if mode == "Q20":
                m = q20
            elif mode == "unassigned":
                m = q20 - self.load("assigned")
            else:
                m = self.load(mode)
            require((m <= q20).all(), "Invalid subset")
            frame = self.frame(m)
            all_counts[mode] = self.sums(m)
            direct = (
                self.grid["direct_Q20"] - self.grid["direct_assigned"]
                if mode == "unassigned"
                else self.grid["direct_" + mode]
            )
            require(np.array_equal(all_counts[mode], direct), "Direct marker counts")
            regions = self.masks if mode == "Q20" else {"main": self.masks["main"]}
            for region, take in regions.items():
                sums = frame.loc[take, ["area", "genic", *GROUPS]].sum(axis=0)
                area, n = int(sums["area"]), int(sums["genic"])
                if region == "main":
                    require(int(all_counts[mode].sum()) == n, "Per-gene sum")
                    if mode == "Q20":
                        keep = frame[take].reset_index(drop=True)
                base = {
                    "sample": self.name,
                    "mode": mode,
                    "region": region,
                    "area_um2": area,
                    "genic": n,
                }
                details = {}
                if mode == "Q20":
                    details = {
                        k: int(v[take].sum()) for k, v in self.grid.items() if k.startswith("control_")
                    }
                metadata.append(dict(**base, **details))
                for key in GROUPS:
                    t = int(sums[key])
                    rows.append(
                        dict(
                            **base,
                            marker=key,
                            count=t,
                            per10k=ratio(1e4 * t, n),
                            mm2=ratio(1e6 * t, area),
                        )
                    )
        require(
            np.array_equal(all_counts.Q20, all_counts.assigned + all_counts.unassigned),
            "Assignment partition",
        )
        return keep, pd.DataFrame(rows), pd.DataFrame(metadata), all_counts


def delete_ranges(frame):
    """Include full section in the extrema so deletion can occur in either or both sections."""
    out = []
    cols = ["area", "genic", *GROUPS]
    full = frame[cols].sum().to_numpy(dtype="i8")
    for width in PLAN["blocks_um"]:
        for oy, ox in offsets(width):
            f = grouped(frame, width, oy, ox)
            part = f[cols].to_numpy(dtype="i8")
            left = np.vstack([full, full - part])
            require((left[:, :2] > 0).all(), "Delete-one denominator is zero")
            record = {
                "block_um": width,
                "y_offset": oy,
                "x_offset": ox,
                "blocks": len(part),
                "max_area_pct": 100 * part[:, 0].max() / full[0],
                "effective_blocks": full[0] ** 2 / (part[:, 0] @ part[:, 0]),
            }
            for key, j, unit in [("mm2", 0, 1e6), ("per10k", 1, 1e4)]:
                q = unit * left[:, 2:] / left[:, j : j + 1]
                for i, gene in enumerate(GROUPS):
                    out.append(
                        dict(
                            **record,
                            marker=gene,
                            metric=key,
                            lo=q[:, i].min(),
                            hi=q[:, i].max(),
                            full=q[0, i],
                        )
                    )
    return pd.DataFrame(out)


def run(name):
    folder = private(RESULTS / name)
    c = Coordinates.get(name)
    frame, totals, qc, genes = c.totals()
    print(
        name,
        totals[
            (totals.region == "main")
            & (totals["mode"] == "Q20")
            & (totals.marker.isin(list(MODULES) + PLAN["singles"][:18]))
        ][["marker", "count", "per10k", "mm2"]]
        .round(3)
        .to_string(index=False),
        flush=True,
    )
    tsv(totals, folder / "totals.tsv")
    tsv(qc, folder / "quality.tsv")
    tsv(genes, folder / "genes.tsv")
    tsv(delete_ranges(frame), folder / "omissions.tsv")
    path = RAW_CACHE / name / "main.parquet"
    frame.to_parquet(path, index=False)
    writej(
        folder / "aggregate.json",
        {
            "name": name,
            "plan": sha(HERE / "plan.json"),
            "code": sha(HERE / "aggregate.py"),
            "raw": sha(c.path / "receipt.json"),
            "ledger": sha(path),
            "outputs": hashes(folder, ["totals.tsv", "quality.tsv", "genes.tsv", "omissions.tsv"]),
        },
    )


def load_main(name):
    folder = RESULTS / name
    info = readj(folder / "aggregate.json")
    path = RAW_CACHE / name
    require(
        info["name"] == name
        and info["plan"] == sha(HERE / "plan.json")
        and info["code"] == sha(HERE / "aggregate.py")
        and info["raw"] == sha(path / "receipt.json")
        and info["ledger"] == sha(path / "main.parquet"),
        "Stale coordinate aggregate",
    )
    check(folder, info["outputs"])
    return pd.read_parquet(path / "main.parquet")


if __name__ == "__main__":
    run(SAMPLES[task()])
