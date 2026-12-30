"""Within-section lineage comparisons and section-level depth diagnostics.

Comparing cells in one section removes a common multiplicative factor but
does not remove local differences in RNA preservation or cell composition.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

if __package__:
    from .common import GENES, OUT, SAMPLES, SEED
    from .stats import boot, typed
else:
    from common import GENES, OUT, SAMPLES, SEED
    from stats import boot, typed

COMPARISONS = [
    ("Cdc42", "Myeloid", "Tumor"),
    ("Rhoj", "Endothelial", "Tumor"),
    ("Rhoj", "Mural", "Tumor"),
    ("Rhoj", "Myeloid", "Tumor"),
    ("Rhoj", "Fibroblast", "Epidermis"),
    ("Rhoj", "Endothelial", "Epidermis"),
    ("Cdc42", "Fibroblast", "Epidermis"),
    ("Cdc42", "Endothelial", "Tumor"),
]


def rank_permutation(x, y):
    """Exact two-sided Spearman diagnostic for the seven sections, including ties.

    A conditional reference over exchangeable ranks, not a test of exposure.
    Model and quality differences can violate exchangeability.
    """
    if not 2 <= len(x) == len(y) <= 8 or not np.isfinite([x, y]).all():
        raise ValueError("Expected 2 to 8 pairs of finite measurements")
    # Twice the midranks, centered, are integers. Permutation preserves both norms.
    a, b = (np.rint(2 * rankdata(v) - len(x) - 1).astype(int) for v in (x, y))
    if not a.any() or not b.any():
        return np.nan, np.nan, 0
    observed = int(a @ b)
    scale = np.sqrt(float(a @ a) * (b @ b))
    totals = np.asarray(list(permutations(b))) @ a
    return observed / scale, (np.abs(totals) >= abs(observed)).mean(), len(totals)


def ratio_interval(a, b, gene):
    """Resample occupied tissue blocks jointly for two distinct lineages.

    A draw with no RNA exposure in either lineage cannot determine its ratio.
    Report the usable draw count and keep the wider envelope of the counting
    approximation and the conditional block percentiles.
    """
    u = pd.concat(
        [a.assign(na=a[gene], ea=a.total, nb=0, eb=0), b.assign(na=0, ea=0, nb=b[gene], eb=b.total)]
    )
    t, blocks = boot(u, ["na", "ea", "nb", "eb"], np.random.default_rng(SEED))
    t = t[(t[:, 1] > 0) & (t[:, 3] > 0)]
    n1, n2 = int(a[gene].sum()), int(b[gene].sum())
    e1, e2 = int(a.total.sum()), int(b.total.sum())
    if e1 <= 0 or e2 <= 0:
        raise ValueError("Both lineages need positive RNA exposure")
    estimate = np.log2((n1 + 0.5) / e1) - np.log2((n2 + 0.5) / e2)
    se = np.sqrt(1 / (n1 + 0.5) + 1 / (n2 + 0.5)) / np.log(2)
    lo, hi = estimate - 1.96 * se, estimate + 1.96 * se
    if len(t):
        v = np.log2((t[:, 0] + 0.5) / t[:, 1]) - np.log2((t[:, 2] + 0.5) / t[:, 3])
        lower, upper = np.percentile(v, [2.5, 97.5])
        lo, hi = min(lower, lo), max(upper, hi)
    return {
        "n_num": n1,
        "n_den": n2,
        "ratio": 2**estimate,
        "lo": 2**lo,
        "hi": 2**hi,
        "exposure_num": e1,
        "exposure_den": e2,
        "blocks": blocks,
        "bootstrap_usable": len(t),
    }


def main():
    Q = pd.read_csv(OUT / "sections.tsv", sep="\t")
    out = []
    for r in Q.region[Q.tier != "C"]:
        T = typed(SAMPLES[r][1])
        T = T[T.region == r]
        for g, num, den in COMPARISONS:
            a, b = T[T.type == num], T[T.type == den]
            if a.total.sum() < 5000 or b.total.sum() < 5000:
                continue
            out.append(dict(gene=g, num=num, den=den, region=r, **ratio_interval(a, b, g)))
    W = pd.DataFrame(out)
    W.to_csv(OUT / "within.tsv", sep="\t", index=False, float_format="%.5g")
    print(W.round(2).to_string())
    A = Q[Q.tier == "A"]
    L = pd.read_csv(OUT / "lineages.tsv", sep="\t")
    diagnostics = []
    for g in GENES:
        tu = L[(L.gene == g) & (L.type == "Tumor")].set_index("region").cpm
        rho, p, n = rank_permutation(A.median_tx, A[f"{g}_cpm"])
        diagnostics.append(
            {
                "gene": g,
                "n": len(A),
                "rho_section": rho,
                "p_section": p,
                "rho_tumor": spearmanr(A.median_tx, tu[A.region])[0],
                "rho_naive": spearmanr(A.median_tx, A[f"{g}_naive_mean"])[0],
                "rank_permutations": n,
            }
        )
    C = pd.DataFrame(diagnostics)
    C.to_csv(OUT / "quality_correlation.tsv", sep="\t", index=False, float_format="%.10g")
    print(C.round(3).to_string())


if __name__ == "__main__":
    main()
