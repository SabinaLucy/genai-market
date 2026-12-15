import unittest
import numpy as np
import pandas as pd
from scripts.update_master_df import repair_raw_macro_rows, scale_feature
from src.ridge_forecast import fit_forecasts

class DatasetRepairTests(unittest.TestCase):
    def setUp(self):
        n = 1200
        self.frame = pd.DataFrame({'vix': 22 + 4*np.sin(np.arange(n)/17),
            'fedfunds': 0.5, 'cpi': 2.0, 'unrate': -0.5,
            'gs10': 0.4, 'indpro': 0.6, 'm2sl': 4.0,
            'sentiment': -0.68}, index=pd.bdate_range('2020-01-01', periods=n))
        self.raw = dict(fedfunds=3.88,cpi=337.196,unrate=4.0,
                        gs10=4.97,indpro=102.2421,m2sl=23532.8)
        for col, value in self.raw.items():
            self.frame.loc[self.frame.index[-1], col] = value

    def test_repair_and_ridge_equivalence(self):
        before = self.frame.copy(deep=True)
        repaired = repair_raw_macro_rows(self.frame.copy(deep=True))
        for col, value in self.raw.items():
            self.assertAlmostEqual(repaired[col].iloc[-1], scale_feature(col,value))
        pd.testing.assert_frame_equal(before.iloc[:-1], repaired.iloc[:-1])
        pd.testing.assert_series_equal(before.vix, repaired.vix)
        pd.testing.assert_series_equal(before.sentiment, repaired.sentiment)
        self.assertEqual(fit_forecasts(before), fit_forecasts(repaired))
        pd.testing.assert_frame_equal(repaired, repair_raw_macro_rows(repaired.copy()))

    def test_mixed_row_rejected(self):
        self.frame.loc[self.frame.index[-1], 'cpi'] = 2.0
        with self.assertRaises(RuntimeError):
            repair_raw_macro_rows(self.frame)

    def test_unrecognized_scale_rejected(self):
        self.frame.loc[self.frame.index[-1], 'm2sl'] = 500
        with self.assertRaises(RuntimeError):
            repair_raw_macro_rows(self.frame)

if __name__ == '__main__':
    unittest.main()
