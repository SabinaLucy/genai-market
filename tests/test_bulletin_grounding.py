import unittest
from unittest.mock import patch
from src import bulletin_generator as bg

class BulletinGroundingTests(unittest.TestCase):
    def test_observed_and_forecast_regimes_are_distinct(self):
        data = dict(current_vix=24.61,predicted_vix=25.2,ci_lower=20,ci_upper=30,
                    ci_coverage=.9,week_of="2026-12-14",horizon=5,
                    observed_regime="ELEVATED",regime="CRISIS",
                    regime_proba={"CRISIS":.6,"ELEVATED":.4})
        with patch.dict(bg._bulletin_cache, {}, clear=True), patch.object(bg,"_call_llm",return_value="Bulletin") as writer:
            self.assertEqual(bg.generate_bulletin(data),"Bulletin")
            prompt = writer.call_args.args[1]
            self.assertIn("Latest completed daily VIX close on 2026-12-14 : 24.61",prompt)
            self.assertIn("Observed regime at daily close: ELEVATED",prompt)
            self.assertIn("Predicted regime five trading days ahead: CRISIS",prompt)
            self.assertEqual(bg.generate_bulletin(data),"Bulletin")
            writer.assert_called_once()
            bg.generate_bulletin(dict(data,week_of="2026-12-15"))
            self.assertEqual(writer.call_count,2)
