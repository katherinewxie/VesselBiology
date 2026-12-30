"""Shell-level tests of Slurm dependency handling, without submitting jobs."""

import os
import subprocess
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).with_name("run.sh").resolve()


@pytest.mark.parametrize("stop", ["check", "verify", "success"])
def test_waiting_for_new_job_records(tmp_path, stop):
    for name in ["perivascular", "response"]:
        path = tmp_path / "results" / "yummer" / name
        path.mkdir(parents=True)
        (path / "verification.json").write_text("{}")
    data = tmp_path / "skin.h5ad"
    data.write_bytes(b"test input for existence check")
    # Simulate sbatch returning success with a cancelled dependency. Earlier job records
    # must never count as fresh confirmations. No real scheduler call is made.
    fake = tmp_path / "sbatch"
    fake.write_text("""#!/bin/bash
set -eu
number=$(wc -l < jobs)
id=$((number + 701))
echo "$id $*" >> jobs
if [[ "$*" == *" --wait "* && "$*" == *"yummer.gtpase.launch "* ]]; then
    step="${!#}"
    if [[ "$NO_RECEIPT" != "$step" ]]; then
        printf '%s %s\\n' "$step" "$id" > "runs/cache/yummer/gtpase/.$step-$id.ok"
    fi
fi
echo "$id"
""")
    fake.chmod(0o700)
    records = tmp_path / "runs/cache/yummer/gtpase"
    records.mkdir(parents=True)
    (records / ".verify-15.ok").write_text("verify 15\n")
    (tmp_path / "jobs").touch()
    env = {
        **os.environ,
        "SKIN_H5AD": str(data),
        "YUMMER_ROOT": str(tmp_path),
        "YUMMER_ANALYSIS_ONLY": "1",
        "NO_RECEIPT": stop,
        "PATH": str(tmp_path) + os.pathsep + "/usr/bin:/bin",
    }
    response = subprocess.run(
        ["bash", str(WORKFLOW), "--finish"],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    jobs = (tmp_path / "jobs").read_text().splitlines()
    if stop != "success":
        assert response.returncode and f"Missing completion record for {stop}" in response.stderr
        if stop == "check":
            assert len(jobs) == 1
        return
    assert response.returncode == 0, response.stderr
    stages = {line.split("--job-name=gt-")[1].split()[0]: line.split()[0] for line in jobs}
    assert all("--account=XHX_LAB" in line for line in jobs)
    line = next(j for j in jobs if j.endswith("launch myeloid_context"))
    assert stages["roles"] in line.split("--dependency=afterok:")[1].split()[0].split(":")
    assert stages["cycle"] in jobs[-1].split("--dependency=afterok:")[1].split()[0].split(":")
    assert all("gt-report" not in line for line in jobs)
