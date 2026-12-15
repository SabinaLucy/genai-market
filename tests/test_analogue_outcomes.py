import unittest
import numpy as np
import pandas as pd
from src.analogues import get_vix_analogues, VIX_MATCH_FEATURES

class AnalogueOutcomes(unittest.TestCase):
    def test_actual_dataset(self):
        df = pd.read_csv("data/processed/master_df.csv", index_col="date", parse_dates=True).sort_index()
        for q in df.index[-20:]:
            results = get_vix_analogues(df, q)
            self.assertEqual(len(results), 3)
            positions = []
            for a in results:
                pos = df.index.get_loc(pd.Timestamp(a["date"]))
                positions.append(pos)
                self.assertGreaterEqual(df.index.get_loc(q)-pos, 90)
                self.assertAlmostEqual(a["similarity"], 1/(1+a["distance"]), places=5)
                self.assertEqual(len(a["match_features"]), len(VIX_MATCH_FEATURES))
                for h in (1,5,10):
                    out = a["forward_outcomes"][str(h)]
                    self.assertEqual(out["date"], df.index[pos+h].date())
                    self.assertLess(df.index[pos+h], q)
                    self.assertAlmostEqual(out["vix"], round(float(df.vix.iloc[pos+h]),2))
                    self.assertAlmostEqual(out["change_points"], round(float(df.vix.iloc[pos+h]-df.vix.iloc[pos]),2))
                    self.assertAlmostEqual(out["change_pct"], round(100*(float(df.vix.iloc[pos+h]/df.vix.iloc[pos])-1),2))
            self.assertTrue(all(abs(i-j)>=20 for n,i in enumerate(positions) for j in positions[n+1:]))
            self.assertEqual(results, get_vix_analogues(df.loc[:q], q))
    def test_short_history(self):
        df = pd.DataFrame({c: np.ones(20) for c in VIX_MATCH_FEATURES}, index=pd.bdate_range("2020-01-01", periods=20))
        self.assertEqual(get_vix_analogues(df, df.index[-1]), [])
