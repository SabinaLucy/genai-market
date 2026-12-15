import unittest
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from src.ridge_forecast import fit_forecasts

class RidgeAlignment(unittest.TestCase):
    def test_forecasts(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame({"vix": 20 * np.exp(rng.normal(0, .12, 1500))}, index=pd.bdate_range("2010-01-01", periods=1500))
        forecasts = fit_forecasts(frame)
        self.assertEqual(set(forecasts), {1, 5, 10})
        for result in forecasts.values():
            self.assertEqual(result["forecast_model"], "ridge_vix_only")
            self.assertLessEqual(result["interval_lo"], result["predicted_vix"])
            self.assertGreaterEqual(result["interval_hi"], result["predicted_vix"])
    def test_active_endpoints(self):
        tree = ast.parse(Path("api/main.py").read_text())
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("predict_endpoint", "bulletin", "_build_current_bulletin", "analogues"):
            self.assertNotIn("_lstm_predict_latest", ast.unparse(funcs[name]))
        for name in ("predict_endpoint", "_build_current_bulletin"):
            self.assertIn("ridge_forecasts", ast.unparse(funcs[name]))
        self.assertIn("_build_current_bulletin()", ast.unparse(funcs["bulletin"]))
        self.assertIn("\"bulletin\": _build_current_bulletin", ast.unparse(funcs["_assistant_services"]).replace("\'", "\""))
        for key in ("ci_lower", "ci_upper", "ci_coverage", "regime_proba", "week_of", "horizon"):
            self.assertIn(key, ast.unparse(funcs["_build_current_bulletin"]))
    def test_driver_scope(self):
        self.assertNotIn("lstm_shap_per_horizon", Path("src/explainability.py").read_text())

if __name__ == "__main__":
    unittest.main()
