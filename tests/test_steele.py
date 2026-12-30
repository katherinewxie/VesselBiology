"""Offline integrity checks for the human report, with no access to raw tissues."""

import base64
import json
import re
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from reporting import steele


class TestSteeleReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.records = steele._records(cls.root)

    def test_mural_ratios_and_unavailable_lepr(self):
        atlas, transfer, _ = steele._gene_results(self.records)
        for r, donors, ratio in ((atlas["ADRA2B"], 15, 4.93), (transfer["ADRA2B"], 10, 5.05)):
            self.assertEqual(r["n"], donors)
            self.assertAlmostEqual(2 ** r["mean"], ratio, places=2)
            self.assertAlmostEqual(r["p_sign"], 2 / 2**donors)
            self.assertAlmostEqual(r["holm"], 5 * r["p_sign"])
        self.assertIsNone(transfer["LEPR"]["mean"])
        self.assertIsNone(transfer["LEPR"]["holm"])
        self.assertEqual(transfer["LEPR"]["values"], [])

    def test_geometry_family(self):
        results = steele._wall_results(self.records)
        self.assertEqual(len(results), 18)
        self.assertEqual(sum(v["bh"] < 0.05 for v in results.values()), 9)
        self.assertEqual(sum(v["holm"] < 0.05 for v in results.values()), 0)
        self.assertAlmostEqual(results["radial_t_if"]["mean"] * 100, 14.4, places=1)
        self.assertAlmostEqual(results["radial_f3_f"]["mean"] * 100, 19.9, places=1)
        self.assertAlmostEqual(results["radial_mac_immune"]["mean"] * 100, -10.5, places=1)

    def test_refuse_to_publish_changed_eligibility(self):
        name = "results/biology/direction2/decision.json"
        decision = deepcopy(self.records[name])
        decision["primary"]["tested"] = True
        with self.assertRaisesRegex(ValueError, "clinical qualification"):
            steele._limits({**self.records, name: decision})

    def test_refuse_inconsistent_donor_estimate(self):
        name = steele.WALLS + "donors.tsv"
        measurements = deepcopy(self.records[name])
        measurements[0]["left"] = "0.9"
        with self.assertRaisesRegex(ValueError, "effect replay"):
            steele._wall_results({**self.records, name: measurements})

    def test_embedded_fields_and_links(self):
        html = steele.render(self.root)
        blob = html.split('id="st-data">', 1)[1].split("</script>", 1)[0]
        data = json.loads(blob)
        # Neither source labels nor cross-study donor identities are needed for plotting.
        self.assertNotRegex(blob, r"\b(?:BK\d+|SSc\d+|CE\d+|V\d\d)\b")
        with np.load(self.root / "results/discovery/views.npz", allow_pickle=False) as archive:
            planes = archive["planes"]
        self.assertEqual(len(data["fields"]), 16)
        for field, plane in zip(data["fields"], planes, strict=True):
            self.assertEqual(base64.b64decode(field["planes"], validate=True), plane.tobytes())
        for href in re.findall('href="([^"]+)"', html):
            self.assertTrue((self.root / "reports" / href).is_file(), href)
