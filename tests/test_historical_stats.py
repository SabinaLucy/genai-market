import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
import pandas as pd
from api.historical_stats import historical_stats
from api.ask_tools import execute, generate

class HistoricalStatsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"vix": [10, 20, 30, 40, float("nan")]},
            index=pd.to_datetime(["2020-03-02", "2020-03-03", "2020-03-04", "2020-03-05", "2020-03-06"]))

    def test_statistics(self):
        result = historical_stats(self.frame, "2020-03-01", "2020-03-31")
        self.assertEqual(result["mean_vix"], 25)
        self.assertEqual(result["observation_count"], 4)
        self.assertEqual(result["max_date"], "2020-03-05")
        self.assertEqual(result["min_vix"], 10)
        self.assertEqual(result["change_pct"], 300)
        self.assertEqual(result["regime_counts"], {"LOW": 1, "ELEVATED": 1, "CRISIS": 2})
        self.assertEqual(result["calendar_counts"], dict.fromkeys(["green","yellow","orange","red"], 1))
        self.assertTrue(result["outside_dataset_bounds"])

    def test_missing_and_invalid(self):
        self.assertEqual(historical_stats(self.frame, "2020-03-07", "2020-03-08")["status"], "no_observations")
        for start, end in [("2020-02-30", "2020-03-01"), ("2021-01-01", "2020-01-01")]:
            self.assertIn("error", historical_stats(self.frame, start, end))
        self.assertIn("error", execute("historical_stats", {"start_date": []}, {"historical_stats": lambda **kw: self.fail()}))

    def test_sequential_tools_and_cache(self):
        client = MagicMock()
        def call(id, name, args):
            return SimpleNamespace(type="tool_use", id=id, name=name, input=args)
        client.messages.create.side_effect = [
            SimpleNamespace(content=[call("a", "forecast", {"horizon": 1}), call("b", "forecast", {"horizon": 5})]),
            SimpleNamespace(content=[call("c", "forecast", {"horizon": 1}), call("d", "forecast", {"horizon": 10})]),
            SimpleNamespace(content=[SimpleNamespace(type="text", text="Done")])]
        service = MagicMock(return_value={"value": 20})
        result = generate(client, "test", "system", [], 100, {"forecast": service})
        self.assertEqual(result.content[0].text, "Done")
        self.assertEqual(service.call_count, 3)
