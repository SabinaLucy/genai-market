import unittest
import numpy as np
import pandas as pd
from src.analogues import get_vix_analogues, VIX_MATCH_FEATURES

class TestVixAnalogues(unittest.TestCase):
    def test_past_only_and_diverse(self):
        idx = pd.bdate_range("2020-01-01", periods=240)
        df = pd.DataFrame({c: np.linspace(10, 30, len(idx)) for c in VIX_MATCH_FEATURES}, index=idx)
        df["regime_label"] = "ELEVATED"
        df["vix_return"] = 0.0
        q = idx[200]
        out = get_vix_analogues(df, q)
        self.assertEqual(len(out), 3)
        positions = [idx.get_loc(pd.Timestamp(a["date"])) for a in out]
        self.assertTrue(all(i <= 110 for i in positions))
        self.assertTrue(all(abs(i-j) >= 20 for i,j in zip(sorted(positions), sorted(positions)[1:])))
        self.assertTrue(all(0 < a["similarity"] <= 1 for a in out))
        self.assertEqual(out, get_vix_analogues(df.iloc[:201], q))
        self.assertEqual(get_vix_analogues(df, idx[10]), [])

if __name__ == "__main__":
    unittest.main()
