"""Exact operating characteristics of the two-sided sign test, assuming independent people."""

from math import comb, fsum

from .freeze import OUT, check, read, require

Q = [60, 70, 75, 80, 85, 90]
MAX = 140


def thresholds(n, denominator):
    # Denominators 40 and 20 correspond to 0.025 and 0.05. Use exact integer arithmetic.
    tails = 0
    for k in range(n // 2 + 1):
        tails += comb(n, k)
        if 2 * denominator * tails > 2**n:
            return k - 1
    raise ValueError("Unexpected test threshold")


def probability(n, errors, q):
    require(n >= 1 and -1 <= errors < n // 2 + 1 and 0 < q < 1, "Invalid scenario")
    return fsum(
        comb(n, k) * (q**k * (1 - q) ** (n - k) + (1 - q) ** k * q ** (n - k)) for k in range(errors + 1)
    )


def collect():
    check()
    values = []
    for n in range(1, MAX + 1):
        item = {"n": n, "p_min": 2 ** (1 - n)}
        for denominator in (40, 20):
            m = thresholds(n, denominator)
            item[str(denominator)] = {
                "max_minority": m,
                "probability": [probability(n, m, k / 100) for k in Q],
            }
        values.append(item)
    return {
        "scope": "Design arithmetic. Assume n independent, informative, non-tied pairs and the stated common direction probability. No biological observations, dropout estimates, expected effects or assurance that a study will attain these probabilities.",
        "labels": Q,
        "values": values,
        "patient_effects": False,
        "condition": "Holm at two-sided 0.05 with two slots. The smaller p value must pass 0.025. The larger needs 0.05 only if the smaller passes. An untested slot counts as one.",
    }


if __name__ == "__main__":
    import json

    obj = collect()
    path = OUT / "pairing.json"
    if path.exists():
        require(obj == read(path), "Design arithmetic changed")
    else:
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    for j, k in enumerate(Q):
        print(
            k,
            [
                (n["n"], round(n["40"]["probability"][j], 3))
                for n in obj["values"]
                if n["40"]["probability"][j] >= 0.8
            ][:2],
        )
