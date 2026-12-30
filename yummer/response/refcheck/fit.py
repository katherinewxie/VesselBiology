"""Learn broad lineage evidence in dissociated reference tumors without fitting the two sections."""

from collections import Counter
from itertools import chain

import numpy as np
import pandas as pd

from arborst.common import readj, require, sha, tsv, writej

from ...core import hashes, private
from ...tumor.discover import normal, top
from ...tumor.matrices import PUBLIC, O, load
from .sources import HERE, QC, SAVE, WORK, off_panel, signed_inputs

P = readj(HERE / "plan.json")
RESPONSE = readj(HERE.parent / "plan.json")
BOUNDARY = readj(O / "boundary.json")
CLASSES = ("tumor", "myeloid", "T", "NK")
OTHER = "unassigned"
LABELS = (*CLASSES, OTHER)
STATES = (
    "cytotoxic",
    "IFN",
    "division",
    "T_core",
    "CD8",
    "inhibitory",
    "naive_memory",
    "regulatory",
    "myeloid",
    "scavenger",
    "inflammatory",
    "chemo_myeloid",
    "granulocyte",
    "chemo_T",
    "processing",
    "synthesis",
    "apoptosis",
    "survival",
    "ERK_feedback",
    "receptor",
    "pigment",
    "matrix",
    "glycolysis_hypoxia",
    "stress",
    "vascular",
    "adhesion",
    "mural",
    "sprouting",
    "TGF",
)
TECHNICAL = (
    "Rpl",
    "Rps",
    "mt-",
    "Hsp",
    "Gm",
    "Hist",
    "H2-",
    "Ifi",
    "Col",
    "Cxcl",
    "Ccl",
    "Cenp",
    "Ccn",
    "Anln",
    "Kif",
    "Tuba",
    "Tubb",
    "Dnmt",
    "Nduf",
    "Mcm",
    "Smc",
    "E2f",
    "Ube",
    "Cdc",
    "Fam83",
    "Uhrf",
    "Tpx2",
    "Mki",
    "Dusp",
    "Igk",
    "Igh",
    "Gbp",
    "H2a",
    "H2b",
    "Eif",
    "Myh",
    "S100",
    "Tgm",
    "Jun",
    "Egr",
    "Atp5",
    "Cox",
)
EXTRA = [
    "Aurka",
    "Aurkb",
    "Dhfr",
    "Cdca3",
    "Cdca8",
    "Rrm1",
    "Rrm2",
    "Gins2",
    "Hmga1",
    "Lig1",
    "Gins1",
    "Tpx2",
    "Ranbp1",
    "Hells",
    "Tacc3",
    "Gmnn",
    "Cdkn2a",
    "Cdkn2b",
    "Mcm2",
    "Brca2",
    "Pttg1",
    "Pcna",
    "Foxm1",
    "Ttk",
    "Smc2",
    "Hmmr",
    "Actb",
    "Actg1",
    "Bhlhe40",
    "Gapdh",
    "Eef1a1",
    "B2m",
    "Ppie",
    "Atf4",
    "Vcl",
    "Ldha",
    "Apoe",
    "Nos2",
    "Vegfa",
    "Tgfb1",
    "Hspa5",
    "Tgfb2",
    "Timp1",
    "Ddit3",
    "Jun",
    "Eno1",
    "Neat1",
    "Cst3",
    "Npm1",
    "Oxct1",
    "Tpt1",
    "Tmsb10",
    "Itgb1",
    "Ubb",
    "Hif1a",
    "Il1b",
    "Il6",
    "Il10",
    "Tgfb3",
    "Mcm5",
    "Xcl1",
]


def source_tokens():
    return {
        "scripts": hashes(HERE, ["sources.py", "fit.py", "plan.json"]),
        "endpoints": sha(HERE.parent / "plan.json"),
        "prior": sha(O / "verification.json"),
        "cluster_audit": sha(QC / "assign.parquet"),
        "public_counts": {s: sha(WORK / s / "anchors.json") for s in PUBLIC},
    }


def excluded(g):
    genes = set(chain.from_iterable(d["genes"].split() for d in RESPONSE["gates"].values()))
    genes.update(chain.from_iterable(n.split() for n in RESPONSE["modules"].values()))
    genes.update(RESPONSE["individual"].split())
    genes.update(chain.from_iterable(n.split() for n in P["anchors"].values()))
    genes.update(BOUNDARY["positive"] + BOUNDARY["second"] + EXTRA)
    genes.update(g[g.str.startswith(TECHNICAL)])
    return genes


def matrix_rich(x, genes):
    z = top(x, genes, P["anchors"]["matrix"].split())
    return ((z > 0).sum(1) >= 2) & (z.sum(1) >= 5)


def proxy_labels(x, obs, g, host):
    """Independent per-library weak labels. No cross-sample clusters train the mapper."""
    require(len(host) == len(obs), "Inconsistent raw cell keys")
    tcr = host[P["anchors"]["T"].split()].sum(axis=1).to_numpy()
    my = host[P["anchors"]["myeloid"].split()].to_numpy()
    my_core = host[P["anchors"]["myeloid_core"].split()].sum(axis=1).to_numpy()
    nk = (host.Nkg7.to_numpy() >= 3) & ((host.Ncr1 + host.Klra8).to_numpy() > 0)
    melanoma = top(x, g, P["anchors"]["tumor"].split())
    y = np.column_stack(
        (
            (melanoma.sum(1) >= 3)
            & ((melanoma > 0).sum(1) >= 2)
            & (tcr == 0)
            & (my.sum(1) <= 2)
            & ~nk
            & ~matrix_rich(x, g),
            ((my > 0).sum(1) >= 3) & (my.sum(1) >= 6) & (my_core >= 2),
            tcr >= 3,
            nk,
        )
    )
    proxy = np.where(y.sum(1) == 1, np.array(CLASSES)[y.argmax(1)], OTHER)
    keep = (obs.n.between(500, 7500) & (obs.mt <= 0.15 * obs.counts)).to_numpy()
    keep &= np.asarray(x.sum(1)).ravel() >= 200
    return proxy[keep], keep


def rates(x, allow):
    num = np.asarray(x.sum(0), dtype="f8").ravel()
    total = num[allow].sum()
    require(total > 0, "Unsupported background or anchor")
    return num / total * 1e4


def panel(names, counts, background, accept, g):
    """All constants and fold memberships are independent of the appearances of the test sections."""
    data = np.stack([counts[n] for n in names])
    lo, hi = np.quantile(data, [0.2, 0.8], axis=0)
    markers, detail = {}, []
    for j, key in enumerate(CLASSES):
        base = np.vstack((np.delete(hi, j, axis=0), background)).max(0)
        ratio = (lo[j] + P["prior"]) / (base + P["prior"])
        score = np.log2(ratio) * np.sqrt(lo[j])
        good = accept & (lo[j] >= P["floor"]) & (ratio >= P["ratio"])
        order = np.argsort(-score, kind="stable")
        ix = order[good[order]][: P["k"]]
        markers[key] = g[ix].tolist()
        for i in ix:
            detail.append(
                {
                    "group": key,
                    "gene": g[i],
                    "lower": lo[j, i],
                    "upper_competitor": base[i],
                    "ratio": ratio[i],
                    "score": score[i],
                }
            )
    require(
        len(set(chain.from_iterable(markers.values()))) == sum(map(len, markers.values())),
        "Transfer markers must be class-specific",
    )
    return markers, detail


def classify(counts, ix, markers, scheme="primary"):
    """Cell evidence is capped within each gene. Every unsupported assignment abstains."""
    cap, threshold, distinct, dominance = {
        "primary": (2, 3, 2, 2),
        "strict": (2, 5, 3, 3),
        "binary": (1, 2, 2, 2),
    }[scheme]
    groups = [ix.get_indexer(markers[k]) for k in CLASSES]
    require(all((v >= 0).all() for v in groups), "Unmeasured transfer marker")
    parts = [counts[:, v] for v in groups]
    support = np.column_stack([(x > 0).sum(1) for x in parts])
    votes = np.column_stack([np.minimum(x, cap).sum(1) for x in parts])
    leading = votes.argmax(1)
    high = votes.max(1)
    runner = np.partition(votes, -2, axis=1)[:, -2]
    keep = (
        (high >= threshold)
        & (high >= dominance * runner)
        & (support[np.arange(len(leading)), leading] >= distinct)
    )
    return np.where(keep, np.array(CLASSES)[leading], OTHER)


def guarded(x, genes, total, marks, calls):
    """Abstain on generic-only or obvious non-target tissue profiles."""
    groups = P["guard_genes"]
    out = calls.copy()
    for key, need in [("T", 1), ("myeloid", 2), ("tumor", 1)]:
        if key == "tumor":
            subset = set(marks[key]) - set(groups["generic"].split())
        else:
            subset = set(marks[key]) & set(groups[key].split())
        n = np.count_nonzero(top(x, genes, sorted(subset)), axis=1)
        out[(out == key) & (n < need)] = OTHER
    z = top(x, genes, groups["stroma"].split())
    support = ((z > 0).sum(1) >= 2) & (z.sum(1) >= 3) & (z.sum(1) * 10000 >= 60 * total)
    out[(out == "tumor") & support] = OTHER
    return out


def sample_markers(x, total, rng):
    """Draw the joint multivariate hypergeometric over markers and an implicit remainder."""
    n = np.array(total, dtype="i8", copy=True)
    left = np.minimum(n, P["depth"])
    data = np.zeros_like(x)
    require(np.all(n >= x.sum(1)), "A marker was counted twice")
    for j in range(x.shape[1]):
        use = x[:, j] > 0
        good = x[use, j]
        hit = rng.hypergeometric(good, n[use] - good, left[use])
        data[use, j] = hit
        left[use] -= hit
        n[use] -= good
    require((left >= 0).all() and (left <= n).all(), "Molecule draw exceeded supply")
    return data


def add_confusion(rows, name, design, truth, observed):
    for k in np.unique(truth):
        ix = truth == k
        freq = Counter(observed[ix])
        rows.append(
            dict(
                library=name,
                design=design,
                proxy=k,
                n=int(ix.sum()),
                **{key: freq[key] for key in LABELS},
            )
        )


def fit():
    signed_inputs()
    private(SAVE)
    refs = {}
    common = None
    genes = None
    clusters = pd.read_parquet(QC / "assign.parquet")
    for s in PUBLIC:
        x, obs, g, valid = load(s)
        if refs:
            require(g.equals(genes), "Public gene order differs")
        genes = g
        common = valid if common is None else common & valid
        y, keep = proxy_labels(x, obs, g, off_panel(s))
        table = clusters[clusters["sample"] == s]
        require(np.array_equal(table.row, np.flatnonzero(keep)), "Pilot clusters misaligned")
        print(s, Counter(y), flush=True)
        require(all((y == k).sum() >= 20 for k in CLASSES), "Too few anchored cells")
        refs[s] = x[keep], y, table.cluster.to_numpy()
    skin, m5 = normal("5w", genes)
    challenge, m9 = normal("9w", genes)
    accept = genes.isin(common & m5 & m9) & ~genes.isin(excluded(genes))
    require(set(P["guard_genes"]["stroma"].split()) <= set(genes[accept]), "Guard overlap")
    fib = matrix_rich(skin, genes)
    background = np.vstack([rates(skin[a], accept) for a in [fib, ~fib]])
    count = {s: np.stack([rates(x[y == k], accept) for k in CLASSES]) for s, (x, y, _) in refs.items()}
    models, details, rows, diag = {}, [], [], []
    for missing in ["all", *PUBLIC]:
        fit_names = [n for n in PUBLIC if n != missing]
        marks, detail = panel(fit_names, count, background, accept, genes)
        print("omit", missing, {k: len(v) for k, v in marks.items()}, flush=True)
        if missing == "all":
            print(marks, flush=True)
        models[missing] = marks
        details.extend(dict(omit=missing, **r) for r in detail)
        keys = pd.Index(list(chain.from_iterable(marks.values())))
        if missing == "all":
            values = top(challenge, genes, keys)
            other = np.where(matrix_rich(challenge, genes), "matrix", "remainder")
            obs = classify(values, keys, marks)
            total = np.asarray(challenge[:, accept].sum(1)).ravel()
            add_confusion(rows, "GSE129218_9w", "skin", other, obs)
            add_confusion(
                rows, "GSE129218_9w", "skin_guard", other, guarded(challenge, genes, total, marks, obs)
            )
            continue
        x, y, group = refs[missing]
        values = top(x, genes, keys)
        observed = classify(values, keys, marks)
        add_confusion(rows, missing, "primary", y, observed)
        add_confusion(diag, missing, "prior_cluster", group, observed)
        add_confusion(diag, missing, "anchor", group, y)
        total = np.asarray(x[:, accept].sum(1)).ravel()
        restricted = guarded(x, genes, total, marks, observed)
        add_confusion(rows, missing, "guard", y, restricted)
        add_confusion(diag, missing, "guard", group, restricted)
        good = total >= P["depth"]
        draw = sample_markers(
            values[good], total[good], np.random.default_rng(P["seed"] + PUBLIC.index(missing))
        )
        add_confusion(rows, missing, "depth", y[good], classify(draw, keys, marks))
    for file, entries in [("panels", details), ("holdout", rows), ("cluster_check", diag)]:
        tsv(pd.DataFrame(entries), SAVE / (file + ".tsv"))
    writej(
        SAVE / "fit.json",
        {
            "study": P["id"],
            "inputs": source_tokens(),
            "allowed": genes[accept].tolist(),
            "models": models,
            "public": list(PUBLIC),
            "training_skin": {"matrix": int(fib.sum()), "remainder": int((~fib).sum())},
            "files": hashes(SAVE, ["panels.tsv", "holdout.tsv", "cluster_check.tsv"]),
        },
    )


if __name__ == "__main__":
    fit()
