"""Download only named, public GEO references. No specimen data are used here."""

import gzip
import os
import re
import subprocess

from arborst.common import require, sha, writej

from ..core import CACHE, private, task

REF = CACHE / "tumor" / "ref"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/"
FAMILY = GEO + "series/GSE208nnn/GSE208205/soft/GSE208205_family.soft.gz"
DURA = GEO + "samples/GSM2945nnn/GSM2945922/suppl/GSM2945922_Melanoma.txt.gz"
PUBLIC = tuple("GSM" + str(i) for i in range(6338762, 6338768))


def get(url):
    require(url.startswith(GEO) and re.fullmatch("[A-Za-z0-9_./:]+", url), "Unexpected GEO URL")
    f = private(REF) / url.split("/")[-1]
    if not f.exists():
        temp = f.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--connect-timeout",
                "25",
                "--max-time",
                "360",
                "--max-filesize",
                "230000000",
                url,
                "-o",
                str(temp),
            ],
            check=True,
        )
        subprocess.run(["gzip", "-t", str(temp)], check=True)
        temp.replace(f)
    print(f.name, f.stat().st_size, flush=True)
    return f


def files(name):
    with gzip.open(get(FAMILY), "rt") as f:
        txt = f.read().split("^SAMPLE = " + name + "\n")[1].split("^SAMPLE = ")[0]
    require("YUMMER1.7" in txt and "whole tumor dissociation" in txt, "GEO specimen changed")
    source = re.findall(r"!Sample_supplementary_file_\d+ = ftp://(.*)", txt)
    require(len(source) == 3 and all(f"/{name}/suppl/{name}_SC146_" in s for s in source), "File list")
    return ["https://" + s for s in source]


def run(j):
    name = PUBLIC[j]
    urls = files(name)
    if j == 0:
        urls.extend([FAMILY, DURA])
    result = {url: sha(get(url)) for url in urls}
    writej(REF / (name + ".json"), result)


if __name__ == "__main__":
    run(task())
