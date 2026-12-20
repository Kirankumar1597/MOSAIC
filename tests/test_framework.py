"""CPU checks using public configurations and synthetic scores only."""

import unittest
import numpy as np
import pandas as pd

from evaluate import ROOT, load, metrics, split


class FrameworkTests(unittest.TestCase):
    def test_alert_threshold(self):
        row = metrics(np.array([0, 1, 1]), np.array([0.0, -0.1, 0.2]))
        self.assertEqual((row["FP"], row["FN"]), (0, 1))
        self.assertAlmostEqual(row["F1"], 2 / 3)
        with self.assertRaises(ValueError):
            metrics(np.array([0, 1]), np.array([0.0, np.nan]))

    def test_eth_allocations(self):
        primary = split("driving_cal")
        pd.testing.assert_frame_equal(primary, split("indoors_cal"))
        self.assertEqual((len(primary), primary.label.sum()), (4663, 2318))

    def test_gate_labels(self):
        fitted = load("config/aeid_fitted.json")
        for row in load("splits/aeid_labels.json"):
            arm = row["allocation"]
            df = pd.read_csv(ROOT / "splits" / arm / "sequences.csv")
            gate = fitted[str(row["label_source_seed"])][arm]["gates"][str(row["draw"])]
            chosen = df[df.role == "calibration"].iloc[gate["indices"]]
            self.assertEqual(chosen.sequence_id.tolist(), row["ids"])

    def test_can_sampling(self):
        labels = pd.read_csv(ROOT / "splits/car/labels.csv")
        negatives = labels.label.eq(0).groupby(labels.key).sum()
        self.assertTrue((negatives.filter(like="stratified") > 0).all())
        self.assertEqual(negatives.filter(like="uniform").eq(0).sum(), 4)
        self.assertEqual(len(split("car")), 6953)

    def test_transfer_manifests(self):
        names = load("splits/transfer_labels.json")
        self.assertEqual(len(names), 16)
        for name in names:
            heldout = split(name)
            self.assertEqual(len(heldout), 5612 if name.startswith("indoors_to_driving") else 3211)


if __name__ == "__main__":
    unittest.main()
