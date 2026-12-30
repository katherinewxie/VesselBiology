"""Pictures for the audit of the fresh cohort before its test. No gene result is read.   python -m vessel_ensembles.audit
Afterwards: python -m vessel_ensembles.audit score    reads judgements.tsv (tile, supported, note) and opens the key.

Rule, written before any picture was seen. Supported: at least two endothelial cells lie on the outline, and the outline follows their nuclei or a lumen.
Not supported: fewer endothelial cells, or an outline that mostly encloses other tissue. Unclear tiles count as not supported. The gate is 80% supported.

200 outlines, balanced over samples and width quarters, in random order without sample names. Gray DAPI, yellow outline, cyan endothelial cells, 5 sheets of 40.
The key (key.tsv) stays closed until judgements.tsv is written.
"""
import cv2
import numpy as np
import pandas as pd

from .fresh import PIXEL, SAMPLES
from .load import SCLE

UM, SIDE, PX = .5, 120, 240  # map pixel in um, side of a tile in um and in screen pixels


def tile(dapi, inst, blood, v):
    h = SIDE / 2 if max(v.length, v.width) < SIDE - 20 else max(v.length, v.width) / 2 + 15
    s = PX / (2 * h)
    m = np.float32([[s, 0, -(v.x - h) * s], [0, s, -(v.y - h) * s]])
    a = cv2.warpAffine(dapi, m @ np.float32([[PIXEL, 0, 0], [0, PIXEL, 0], [0, 0, 1]]), (PX, PX), flags=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(a, [2, 99.7])
    a = cv2.cvtColor((np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 200).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    q = cv2.warpAffine((inst == v.vessel).astype(np.uint8), m @ np.float32([[UM, 0, 0], [0, UM, 0], [0, 0, 1]]), (PX, PX), flags=cv2.INTER_NEAREST)
    cv2.drawContours(a, cv2.findContours(q, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 220, 255), 1)
    for x, y in blood:
        p = int((x - v.x + h) * s), int((y - v.y + h) * s)
        if 0 <= p[0] < PX and 0 <= p[1] < PX:
            cv2.circle(a, p, 3, (255, 255, 0), 1)
    cv2.line(a, (8, PX - 8), (8 + int(20 * s), PX - 8), (255, 255, 255), 2)  # 20 um
    return a


def main():
    rng, rows = np.random.default_rng(23917), []
    for s in SAMPLES:
        v = pd.read_parquet(SCLE / "tables" / f"{s}.9.vessels.parquet")
        v["quarter"] = pd.qcut(v.width, 4, labels=False, duplicates="drop")
        for _, g in v.groupby("quarter"):
            rows.append(g.sample(min(6, len(g)), random_state=int(rng.integers(1 << 30))).assign(sample=s))
    k = pd.concat(rows).sample(frac=1, random_state=23917).head(200).reset_index(drop=True)
    dst = SCLE / "audit"
    dst.mkdir(exist_ok=True)
    k[["sample", "vessel", "quarter", "width", "length", "depth"]].to_csv(dst / "key.tsv", sep="\t", index_label="tile")
    tiles = {}
    for s, g in k.groupby("sample"):
        dapi, c = np.load(SCLE / "dapi" / f"{s}.npy", mmap_mode="r"), pd.read_parquet(SCLE / "tables" / f"{s}.9.cells.parquet", columns=["x", "y", "type"])
        blood, dapi = c.loc[c.type == "BEC", ["x", "y"]].to_numpy(), np.asarray(dapi)
        with np.load(SCLE / "maps" / f"{s}.9.npz") as z:
            inst = z["instance"]
        for i, v in g.iterrows():
            tiles[i] = tile(dapi, inst, blood, v)
    for p in range(0, len(k), 40):
        sheet = np.zeros((5 * (PX + 4), 8 * (PX + 4), 3), np.uint8)
        for j in range(p, min(p + 40, len(k))):
            r, c = divmod(j - p, 8)
            t = tiles[j].copy()
            cv2.putText(t, str(j), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (80, 160, 255), 2)
            sheet[r * (PX + 4):r * (PX + 4) + PX, c * (PX + 4):c * (PX + 4) + PX] = t
        cv2.imwrite(str(dst / f"sheet{p // 40}.png"), sheet)
    print(len(k), "outlines drawn")


def score():
    import json
    from .private import OUT
    dst = SCLE / "audit"
    k = pd.read_csv(dst / "key.tsv", sep="\t").merge(pd.read_csv(dst / "judgements.tsv", sep="\t"), on="tile", validate="one_to_one")
    assert len(k) == len(pd.read_csv(dst / "key.tsv", sep="\t")) and k.supported.isin([0, 1]).all()
    q = dict(outlines=len(k), supported=int(k.supported.sum()), share=float(k.supported.mean()), by_quarter=k.groupby("quarter").supported.mean().round(3).to_dict(), by_sample=k.groupby("sample").supported.mean().round(3).to_dict(), passed=bool(k.supported.mean() >= .8), judged_by="Claude, blinded to sample and results")
    (OUT / "scle").mkdir(parents=True, exist_ok=True)
    k.to_csv(OUT / "scle/audit.tsv", sep="\t", index=False, float_format="%.4g")
    (OUT / "scle/audit.json").write_text(json.dumps(q, indent=1))
    print(q)


if __name__ == "__main__":
    import sys
    score() if "score" in sys.argv else main()
