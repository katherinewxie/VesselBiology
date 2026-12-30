"""Post hoc falsification check using a disjoint set of positive endothelial genes."""

import numpy as np

from arborst import geometry
from arborst.common import readj, require, sha, writej

from .core import CACHE, CHECKS, OUT, ROOT, RULE, SAMPLES, hashes, protocol, task
from .infer import inputs, save, section
from .tiles import anatomy, frame, measure, prediction


def alternative(cells):
    # A new input screen used only as a diagnostic. Exclusions and geometry stay fixed.
    positive = CHECKS["held"] + CHECKS["auxiliary"]
    require(not set(positive).intersection(RULE["core"] + RULE["blood"]), "Overlapping evidence")
    counts = cells[positive].to_numpy()
    n, k = counts.sum(axis=1), (counts > 0).sum(axis=1)
    gate = cells[["Ecscr", "Clec14a", "Nos3", "Vwf"]].sum(axis=1).to_numpy() > 0
    prox, flt, pdpn, lyve = cells[RULE["exclude"]].to_numpy().T > 0
    exclusion = prox | (flt & pdpn)
    ambiguous = (k >= 2) | (n >= 3) | (flt & pdpn) | (prox & (flt | pdpn | lyve))
    blood = (k >= 2) & (n >= 4) & gate & ~exclusion
    return np.select([blood, ambiguous], ["blood", "uncertain"], "other")


def run(name):
    grid, cells, nuclei = inputs(name)
    data = section(name, "base", grid, cells, nuclei)
    data.cells["call"] = alternative(cells[cells.main])
    features = geometry.build_features(data, protocol())
    save(name, "alternative", features, 8)
    del features, data
    a = anatomy(name)
    w = prediction(a, "alternative", distances=False)
    base = prediction(a, distances=False)
    folder = CACHE / name / "alternative"
    tile = measure(a, w, frame(a))
    tile.to_parquet(folder / "fields.parquet", index=False)
    record = {
        "sample": name,
        "shared_calls": int((base.calls & w.calls).sum()),
        "shared_um2": int(((base.ids > 0) & (w.ids > 0)).sum()),
        "base_calls": int(base.calls.sum()),
        "alternate_calls": int(w.calls.sum()),
        "base_um2": int((base.ids > 0).sum()),
        "alternate_um2": int((w.ids > 0).sum()),
        "inputs": sha(OUT / name / "base/receipt.json"),
        "code": hashes(ROOT, ["yummer/alternative.py", "yummer/tiles.py"]),
        "files": hashes(folder, ["fields.parquet", "receipt.json"]),
    }
    require(readj(folder / "receipt.json")["n_calls"] == record["alternate_calls"], "Recheck calls")
    writej(folder / "diagnostic.json", record)
    print(record)


if __name__ == "__main__":
    run(SAMPLES[task()])
