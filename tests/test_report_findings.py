"""Regression checks for the data shown in the finding tabs, using local study records."""

import json
import math
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from reporting import matched, mouse, steele, study

ROOT = Path(__file__).resolve().parents[1]


class HumanFindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = steele._records(ROOT)

    def test_near_far_points_keep_the_field_donor_order(self):
        contrasts = steele._wall_results(self.data)
        for key, result in contrasts.items():
            if key.startswith("radial_"):
                expected = [
                    [float(row["left"]), float(row["right"])]
                    for row in sorted(
                        self.data[steele.WALLS + "donors.tsv"], key=lambda r: r["donor"]
                    )
                    if row["id"] == key
                ]
                self.assertEqual(result["pairs"], expected)
                self.assertAlmostEqual(result["near"] - result["far"], result["mean"])

    def test_residency_odds_and_epithelial_control(self):
        _, estimates = steele._residency(self.data)
        planned, outside, *_, ssc = estimates
        slope = self.data[steele.MORPH + "atlas/summary.json"]["Q4"]["slope"]
        for key in ("mean", "lo", "hi"):
            self.assertAlmostEqual(math.log(planned[key]), slope[key])
        self.assertGreater(planned["lo"], 1)
        for row in (outside, ssc):
            self.assertLess(row["lo"], 1)
            self.assertGreater(row["hi"], 1)

    def test_venous_comparison_and_insufficient_replication(self):
        _, scores = steele._veins(self.data)
        self.assertEqual(scores, sorted(scores))
        self.assertEqual((len(scores), sum(x > 0 for x in scores)), (14, 13))
        key = steele.ENSEMBLE + "ssc/claims_main.json"
        changed = deepcopy(self.data[key])
        changed["C"]["donors"] = 5
        with self.assertRaisesRegex(ValueError, "replication status"):
            steele._veins({**self.data, key: changed})


class MouseFindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = mouse.verify(ROOT)
        rows = mouse.rows(ROOT / mouse.EXPORT / "tumor/contrasts.tsv")
        cls.ledger = {(r["family"], r["scenario"], r["metric"]): r for r in rows}
        cls.limits = json.loads((ROOT / "yummer/tumor/checks.json").read_text())[
            "calipers"
        ]
        cls.record = matched.load(ROOT, cls.data, cls.limits)
        whole = mouse.rows(ROOT / mouse.EXPORT / "whole/comparison.tsv")
        cls.fields = [
            mouse.field_data(
                ROOT, s, cls.data["keys"], j, cls.ledger, whole, cls.record
            )[0]["fields"]
            for j, s in enumerate(cls.data["samples"])
        ]
        cls.metrics = matched.outcomes(cls.record, cls.fields, cls.ledger)

    def test_six_feature_matching_without_reuse(self):
        self.assertEqual(self.record["eligible"], [176, 153])
        self.assertEqual(self.record["admissible"], 183)
        self.assertEqual(self.record["blocks"], [12, 13])
        self.assertEqual(self.record["start"], 9)
        self.assertEqual(self.record["pairs"][9], [55, 268])
        for side in zip(*self.record["pairs"], strict=True):
            self.assertEqual(len(set(side)), 32)
        gaps = np.abs(np.diff(self.record["values"], axis=1))[:, 0]
        self.assertTrue(np.all(gaps <= [100, 15, 2000, 0.10, 0.10, 120]))
        with self.assertRaisesRegex(ValueError, "caliper"):
            matched.load(ROOT, self.data, dict(self.limits, edge_um=50))

    def test_equal_patch_weights_and_paired_directions(self):
        for key, means, direction, median in (
            ("profile_mm2", [82.298, 144.389], (23, 0, 9), 75),
            ("multi_mm2", [43.218, 65.881], (16, 6, 10), 9.175),
            ("four_mm2", [16.439, 13.409], (7, 14, 11), 0),
            ("small_mm2", [65.859, 130.980], (22, 1, 9), 95.677),
            ("wall_pct", [2.174, 2.495], (18, 0, 14), 0.494),
            ("multi_pct", [1.796, 1.740], (16, 1, 15), 0.076),
            ("four_pct", [1.174, 0.616], (7, 10, 15), 0),
            ("small_pct", [1.000, 1.879], (21, 0, 11), 0.945),
        ):
            result = self.metrics[key]
            self.assertEqual(np.shape(result["values"]), (32, 2))
            np.testing.assert_allclose(result["means"], means, atol=0.0005)
            self.assertEqual(
                (result["higher"], result["tied"], result["lower"]), direction
            )
            self.assertAlmostEqual(result["median"], median, places=3)
        self.assertIn("32 matched pairs", study.summary(ROOT))
        self.assertIn("144.4", study.summary(ROOT))

    def test_one_to_three_cell_group_is_the_patchwise_complement(self):
        for total, _, four, small in (
            matched.DENSITY_DISPLAY,
            matched.COVERAGE_DISPLAY,
        ):
            np.testing.assert_allclose(
                np.asarray(self.metrics[small]["values"])
                + self.metrics[four]["values"],
                self.metrics[total]["values"],
            )

    def test_masked_area_and_original_anchors(self):
        # Pair 01 has five anchors on both sides and slightly different tumor areas.
        a, b = (
            side[idx]
            for side, idx in zip(self.fields, self.record["pairs"][0], strict=True)
        )
        self.assertEqual(a["counts"][1], b["counts"][1])
        self.assertLess(a["inside"], b["inside"])
        self.assertGreater(*self.metrics["profile_mm2"]["values"][0])
        # In pair 07 a wall crosses the sensitive patch without an anchor there.
        self.assertEqual(self.metrics["profile_mm2"]["values"][6][0], 0)
        self.assertGreater(self.metrics["wall_pct"]["values"][6][0], 0)
        changed = deepcopy(self.fields)
        changed[0][self.record["pairs"][0][0]]["counts"][1] += 1
        with self.assertRaisesRegex(ValueError, "anchor counts"):
            matched.outcomes(self.record, changed, self.ledger)

    def test_reject_wrong_pair_order_or_unmatched_rates(self):
        altered = {
            **self.data,
            "tumor": {**self.data["tumor"], "pairs": self.record["pairs"][::-1]},
        }
        with self.assertRaisesRegex(ValueError, "archived pair order"):
            matched.load(ROOT, altered, self.limits)
        ledger = self.ledger.copy()
        ledger["pairing", "rna", "profile_mm2"] = ledger[
            "domain", "main", "profile_mm2"
        ]
        with self.assertRaisesRegex(ValueError, "paired profile_mm2"):
            matched.outcomes(self.record, self.fields, ledger)

    def test_distinct_cell_and_profile_denominators(self):
        chart, gap = mouse.distance_data(ROOT, self.data)
        counts = mouse.vascular_counts(self.data, chart)
        self.assertEqual(
            [(x["mural"], x["multi"]) for x in counts], [(106, 271), (54, 338)]
        )
        self.assertEqual([x["blood"] for x in counts], [1428, 1585])
        self.assertEqual([x["tumor"] for x in counts], [56809, 32677])
        self.assertAlmostEqual(float(gap["standard"]), 25.1, places=1)
        self.assertAlmostEqual(float(gap["marginal"]), 28.3, places=1)

    def test_division_definitions_and_denominators(self):
        plans = {
            key: json.loads((ROOT / f"yummer/{key}.json").read_text())
            for key in ("tumor/plan", "response/plan")
        }
        chart, _ = mouse.distance_data(ROOT, self.data)
        rates = chart["fraction"]["values"]
        stats = mouse.vascular_counts(self.data, chart)
        html = mouse.division_definitions(ROOT, plans, rates, stats)
        self.assertIn("at least 0.6%", html)
        self.assertIn("without using pre-existing cell-type annotations", html)
        for names in (plans["tumor/plan"]["positive"], self.data["response"]["programs"]["division"].split()):
            self.assertIn(", ".join(f"<i>{name}</i>" for name in names), html)
        for value in ("75,391", "56,809", "16,760", "29.5%", "62,517", "32,677", "18,900", "57.8%"):
            self.assertIn(f">{value}</td>", html)
        changed = deepcopy(stats)
        changed[0]["cycle"] += 1
        with self.assertRaisesRegex(ValueError, "division share"):
            mouse.division_definitions(ROOT, plans, rates, changed)
        plans["response/plan"]["gates"]["tumor"]["per10k"] = 6
        with self.assertRaisesRegex(ValueError, "marker rules"):
            mouse.division_definitions(ROOT, plans, rates, stats)

    @unittest.skipUnless(
        all((ROOT / "runs/cache/yummer/tumor/matrices" / name / "rna.npz").is_file()
            for name in mouse.SAMPLES),
        "requires private YUMMER matrices and blood-wall maps",
    )
    def test_original_cell_calls_by_distance(self):
        """Recompute the figure from the signed matrices, centroids and wall pixels."""
        from scipy.spatial import cKDTree

        from yummer.perivascular import base as pv
        from yummer.perivascular import replay
        from yummer.response import base
        from yummer.tumor.measure import load_wall

        chart, _ = mouse.distance_data(ROOT, self.data)
        for name, series in zip(mouse.SAMPLES, chart["fraction"]["values"], strict=True):
            x, obs, genes = base.matrix(name)
            region = base.cell_masks(obs, base.read_masks(name))["main"]
            labels, _ = base.annotate(*base.gate_matrix(x, genes), obs.transcript_counts.to_numpy())
            calls, gene, _ = replay.labels(obs, x, genes, base.PLAN)
            np.testing.assert_array_equal(labels == "tumor", calls["tumor"])
            tumor = region & calls["tumor"]
            positive = tumor & gene("division")[1]
            wall = load_wall(name, "base")[0] > 0
            centers = obs[["y_um", "x_um"]].to_numpy().astype(int)
            distances, _ = cKDTree(np.argwhere(wall)).query(centers)
            band = pv.bands(distances)
            self.assertEqual(region.sum(), self.data["response"]["summary"]["cells"][name]["n"])
            for k, mask in ((3, positive), (4, tumor)):
                np.testing.assert_array_equal(
                    np.bincount(band[mask], minlength=4), [row[k] for row in series[1:]]
                )

    def test_expression_ratios_and_rates_per_million(self):
        ec = self.data["pv"]["ec"]
        cells, groups = mouse.expression_rows(ROOT, ec)
        self.assertEqual(cells, [55598, 31528])
        for row in groups["endothelium"]:
            original = next(item for item in ec if item[0] == row["label"])
            np.testing.assert_allclose(
                [row["sensitive"], row["resistant"]], np.array(original[-2:]) * 100
            )
        for group, expected in (
            ("endothelium", [7.147, 0.657, 0.304]),
            ("tumor", [0.456, 0.979]),
        ):
            observed = [r["resistant"] / r["sensitive"] for r in groups[group]]
            np.testing.assert_allclose(observed, expected, atol=0.0005, rtol=0)

    def test_reject_reversed_endothelial_rates(self):
        ec = deepcopy(self.data["pv"]["ec"])
        receptor = next(row for row in ec if row[0] == "Aplnr")
        receptor[-2:] = reversed(receptor[-2:])
        with self.assertRaisesRegex(ValueError, "Aplnr"):
            mouse.expression_rows(ROOT, ec)
