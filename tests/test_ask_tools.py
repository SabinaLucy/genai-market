import unittest
from api.ask_tools import execute

class ToolTests(unittest.TestCase):
    def test_forecast(self):
        self.assertEqual(execute("forecast", {"horizon":5}, {"forecast":lambda horizon: {"value":horizon,"forecast_model":"private"}}), {"value":5})
    def test_invalid_horizon(self):
        self.assertIn("error", execute("forecast", {"horizon":2}, {"forecast":lambda **kw: self.fail()}))
    def test_unknown_tool(self):
        self.assertIn("error", execute("shell", {}, {}))
    def test_failure(self):
        def fail():
            raise RuntimeError("private")
        self.assertEqual(execute("headlines", {}, {"headlines":fail}), {"error":"Requested data is temporarily unavailable"})
