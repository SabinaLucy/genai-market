import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from api import main
from src.ridge_forecast import fit_forecasts

class APIAlignment(unittest.TestCase):
    def test_latest_regime_refresh(self):
        state = main.AppState()
        state.master_df = pd.DataFrame({"vix": [24.0], "regime_label": ["LOW"], "sentiment": [0.0]}, index=pd.to_datetime(["2026-12-14"]))
        state.latest_vix_date = "2026-12-14"
        with patch.object(main, "state", state):
            client = TestClient(main.app)
            for value, expected in [(19.99, "LOW"), (20, "ELEVATED"), (30, "CRISIS"), (29.99, "ELEVATED")]:
                with patch.object(main, "_fetch_live_vix", return_value=(value, "2026-12-15T10:00:00-05:00")):
                    payload = client.get("/latest").json()
                    self.assertEqual(payload["regime"], expected)
                    self.assertEqual(payload["vix"], value)
            for stale in [(None, None), (35, "2026-12-13T10:00:00-05:00")]:
                with patch.object(main, "_fetch_live_vix", return_value=stale):
                    payload = client.get("/latest").json()
                    self.assertEqual(payload["regime"], "ELEVATED")
                    self.assertEqual(payload["data_source"], "csv_fallback")

    def test_api_responses(self):
        frame = pd.read_csv("data/processed/master_df.csv", index_col="date", parse_dates=True)
        forecasts = fit_forecasts(frame)
        regime = {"observed_regime": main._vix_to_regime(float(frame.vix.iloc[-1])), "regime": "ELEVATED", "regime_probabilities": {"LOW": .2, "ELEVATED": .7, "CRISIS": .1}}
        drivers = {"top_drivers": [], "stability_rho": None, "granger_sig": []}
        state = main.AppState()
        state.master_df = frame
        state.ridge_forecasts = forecasts
        state.latest_vix_date = str(frame.index[-1].date())
        state.expl_cache = None
        with patch.object(main, "state", state), patch.object(main, "_regime_predict_latest", return_value=regime), patch.object(main, "_local_explanation", return_value={**drivers, "explanation_is_local": True, "explanation_status": "available", "explanation_scope": "local_regime_classifier_margin"}), patch.object(main, "generate_bulletin", return_value="Test bulletin") as writer:
            client = TestClient(main.app)
            for h in (1, 5, 10):
                response = client.post("/predict", json={"horizon": h})
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["forecast_model"], "ridge_vix_only")
                self.assertEqual(data["observed_regime"], regime["observed_regime"])
                self.assertEqual(data["regime_horizon_trading_days"], 5)
                self.assertFalse(data["regime_probability_calibrated"])
                self.assertEqual(data["predicted_vix"], forecasts[h]["predicted_vix"])
                self.assertEqual(data["current_vix"], round(float(frame.vix.iloc[-1]), 2))
            response = client.get("/bulletin")
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["predicted_vix"], forecasts[5]["predicted_vix"])
            self.assertEqual(writer.call_args.args[0]["ci_lower"], forecasts[5]["interval_lo"])
            self.assertEqual(writer.call_args.args[0]["regime_proba"], regime["regime_probabilities"])
            self.assertEqual(client.get("/analogues").status_code, 200)
            shap_response = client.get("/shap")
            self.assertEqual(shap_response.status_code, 200)
            self.assertTrue(shap_response.json()["explanation_is_local"])
            self.assertEqual(shap_response.json()["explanation_status"], "available")
            self.assertTrue(writer.call_args.args[0]["explanation_is_local"])
            self.assertTrue(client.get("/health").json()["models_loaded"])

if __name__ == "__main__":
    unittest.main()
