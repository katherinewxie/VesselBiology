"""Exercise successful and deliberately inconsistent archives with tiny test ledgers."""

import json
from pathlib import Path

import pytest

from .compare_runs import PREFIX, compare, fingerprint


def make_archive(directory, job, row="1", raw="a", value=1):
    directory.mkdir()
    stages = ["skin_intake", "native_R", "native_S"]
    jobs = {key: f"{job}-{key}" for key in stages}
    record = {
        "study": "mouse-gtpase-1",
        "status": "verified",
        "job": job,
        "stage": "verify",
        "stages": stages,
        "jobs": jobs,
        "summary": {"value": value},
        "cache": {"matrix": "digest"},
    }
    for key in stages:
        source = {"input_sha256": raw} if key == "skin_intake" else {"raw": {"matrix": key}}
        part = {**source, "job": jobs[key], "status": "verified", "stage": key, "study": record["study"]}
        (directory / f"{key}.json").write_text(json.dumps(part))
    (directory / "value.tsv").write_text(f"value\n{row}\n")
    record["files"] = {str(PREFIX / p.name): fingerprint(p) for p in directory.iterdir()}
    (directory / "verify.json").write_text(json.dumps(record))
    return directory


def test_byte_comparison(tmp_path: Path):
    a = make_archive(tmp_path / "a", "1")
    b = make_archive(tmp_path / "b", "2")
    assert compare(a, b)["byte_identical_tables"] == 1
    with pytest.raises(ValueError, match="Shared job"):
        compare(a, a)
    (b / "value.tsv").write_text("value\n1.0\n")
    with pytest.raises(ValueError, match="Changed artifact"):
        compare(a, b)
    (b / "extra.tsv").write_text("unexpected")
    with pytest.raises(ValueError, match="unregistered"):
        compare(a, b)


@pytest.mark.parametrize(
    ("change", "expected"),
    [({"row": "1.0"}, "tables"), ({"raw": "changed"}, "raw"), ({"value": 2}, "summary")],
)
def test_compare_changed(tmp_path, change, expected):
    a = make_archive(tmp_path / "a", "1")
    b = make_archive(tmp_path / "b", "2", **change)
    with pytest.raises(ValueError, match=f"Different {expected}"):
        compare(a, b)
