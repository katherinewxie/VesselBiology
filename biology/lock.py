"""Protect the Stage II analysis plan before null calibration, technical work or contrasts."""

from pathlib import Path

from arborst.common import CFG, RES, RUN, hash_files, load_yaml, now, readj, require, sha, verify, writej

LOCK = RUN / "biology" / "plan.json"


def check(create=False):
    path = CFG / "biology.yaml"
    release = RES / "stage1_release.json"
    primary = RES / "decision.json"
    plan = load_yaml(path)
    base = load_yaml(CFG / "protocol.yaml")
    require(
        sha(release) == "a1721d5d701c35298a48a2ea63d5ca9c6d1ac9c2dd648213adacfa0a5c4b3398"
        and readj(release)["artifacts"]["decision"]["sha256"] == sha(primary),
        "Unrecognized Stage I evidence",
    )
    decision = readj(primary)
    require(
        decision["protocol_sha256"] == sha(CFG / "protocol.yaml")
        and plan["gates"]["required_reference"] == "independent_reader",
        "Unrecognized evidence requirement",
    )
    for k, v in base["decision"].items():
        if isinstance(v, (float, int)) or k in (
            "required_reference",
            "status_if_proxy",
            "differential_check",
        ):
            require(plan["gates"].get(k) == v, "Stage I rule changed " + k)
    for k in ("direction1", "direction2"):
        require(set(plan["qualification"][k]) <= set(decision["endpoints"]), "Unrecognized measurement")
    require(
        plan["primary"]["family_size"] == 2 and plan["primary"]["multiplicity"] == "Holm",
        "Primary multiplicity family changed",
    )
    if create and not LOCK.exists():
        require(
            not (RES / "biology" / "synthetic" / "calibration.json").exists(),
            "Calibration exists before plan",
        )
        writej(
            LOCK,
            {
                "utc": now(),
                "scope": "Prospective design for two blood vessel questions. Calibration uses synthetic nulls only. Biological inference requires qualified measurements.",
                "inputs": hash_files(
                    [
                        path,
                        release,
                        primary,
                        CFG / "protocol.yaml",
                        Path(__file__),
                        *(Path("prompts/prompts").glob("0[89]*.md")),
                    ]
                ),
            },
        )
    verify(readj(LOCK)["inputs"])
    return plan


if __name__ == "__main__":
    check(create=True)
    print(sha(LOCK))
