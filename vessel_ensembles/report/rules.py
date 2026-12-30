"""Claim A under the two rules of PLAN.md that claims.py does not run: over 150 um from the epidermis, and endothelial centers as vessels. Atlas only.
Run after the claims were frozen, so it can weaken claim A and cannot change it.   python -m vessel_ensembles.report.rules"""
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ..claims import SHARE, one_sided
from ..field import one
from ..load import regions, table_size
from ..pairs import excess
from ..private import OUT, PROGRAMS, rates
from ..summary import describe


def main():
    out, n = {}, list(PROGRAMS)
    with ProcessPoolExecutor(6) as ex:
        rate = rates("atlas", ex).BEC
        for name, v in (("as frozen", {}), ("over 150 um from epidermis", dict(depth=150)), ("endothelial centers as vessels", dict(outlines="centers"))):
            M, q = {}, {}
            for r in ex.map(one, [("atlas", *j, rate, v) for j in sorted(regions("atlas"), key=lambda j: -table_size("atlas", *j))]):
                for d, m in r.items():
                    M[d] = M.get(d, 0) + m
            for d, m in M.items():
                s, f = (1e4 * z for z in excess(m[:2]))
                g = lambda z, p: z[n.index(p)]
                e = lambda z: (g(z, "arterial") + g(z, "venous")) / 2
                q[d] = dict(ifn=g(f, "interferon") - SHARE * g(s, "interferon"), identity=SHARE * e(s) - e(f))
            t = pd.DataFrame(q).T
            out[name] = dict(ifn=describe(t.ifn), identity=describe(t.identity), p=max(one_sided(t.ifn), one_sided(t.identity)))
            print(name, "p", f"{out[name]['p']:.3g}", {k: (round(out[name][k]["mean"], 2), round(out[name][k]["lo"], 2), round(out[name][k]["hi"], 2), out[name][k]["positive"]) for k in ("ifn", "identity")})
    (OUT / "atlas/rules_a.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
