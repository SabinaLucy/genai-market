import unittest
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from src.explainability import classifier_snapshot, local_regime_drivers

class RegimeExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(180, 3))
        cls.cols = ["vix", "sentiment", "spread"]
        cls.le = LabelEncoder().fit(["LOW", "ELEVATED", "CRISIS"])
        y = np.digitize(x[:, 0] + x[:, 1], [-0.5, 0.5])
        cls.clf = XGBClassifier(n_estimators=12, max_depth=3, n_jobs=1,
                                random_state=42, objective="multi:softprob")
        cls.clf.fit(x, y)
        cls.row = pd.Series(x[0], index=cls.cols)

    def test_local_additivity(self):
        out = local_regime_drivers(self.clf, self.le, self.cols, self.row)
        self.assertTrue(out["explanation_is_local"])
        self.assertAlmostEqual(out["base_value"] + sum(out["all_contributions"].values()),
                               out["model_output"], places=4)
        _, labels, p = classifier_snapshot(self.clf, self.le, self.cols, self.row)
        self.assertEqual(out["explained_regime"], labels[np.argmax(p)])
        self.assertAlmostEqual(sum(p), 1, places=6)
        for d in out["top_drivers"]:
            self.assertEqual(d["direction"], "supports" if d["shap_value"] > 0 else
                             "opposes" if d["shap_value"] < 0 else "neutral")

    def test_invalid_features(self):
        row = self.row.copy()
        row.iloc[0] = np.nan
        with self.assertRaises(ValueError):
            classifier_snapshot(self.clf, self.le, self.cols, row)
        with self.assertRaises(KeyError):
            classifier_snapshot(self.clf, self.le, self.cols, self.row.drop("vix"))

    def test_duplicate_features(self):
        with self.assertRaises(ValueError):
            classifier_snapshot(self.clf, self.le, ["vix", "vix"], self.row)

if __name__ == "__main__":
    unittest.main()
