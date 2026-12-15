import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from api import main
from api.ask_assistant import AssistantRequest, _messages
from src.ai_budget import BudgetedClient

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        main.limiter.reset()
        self.client = TestClient(main.app)

    def tearDown(self):
        main.limiter.reset()

    def test_floating_context_and_tool_round(self):
        raw = MagicMock()
        raw.messages.create.side_effect = [
            SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="one", name="historical_stats", input={"start_date":"2020-01-01","end_date":"2020-12-31"})]),
            SimpleNamespace(content=[SimpleNamespace(type="text", text="Verified historical result")]),
        ]
        stats = MagicMock(return_value={"observation_count": 252})
        with patch("api.ask_assistant._get_client", return_value=(BudgetedClient(raw), "claude")), patch.object(main, "_assistant_services", return_value={"historical_stats":stats}):
            res = self.client.post("/ask", json={"question":"Explain this year","page_context":{"page":"market","tab":"compare","year_a":2020,"year_b":2022}})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["answer"], "Verified historical result")
        stats.assert_called_once_with(start_date="2020-01-01", end_date="2020-12-31")
        self.assertEqual(raw.messages.create.call_args.kwargs["max_tokens"], 650)

    def test_billing_error_contract(self):
        class BillingError(Exception):
            status_code = 400
        raw = MagicMock()
        raw.messages.create.side_effect = BillingError("credit balance too low")
        with patch("api.ask_assistant._get_client", return_value=(BudgetedClient(raw), "claude")):
            res = self.client.post("/ask", json={"question":"Explain volatility"})
        self.assertEqual(res.status_code, 503)
        self.assertNotIn("credit balance", res.text)

    def test_history_budget(self):
        body = AssistantRequest(question="Continue", history=[{"role":"user" if i%2==0 else "assistant","content":str(i)*4000} for i in range(10)])
        messages = _messages(body)
        self.assertLessEqual(sum(len(m["content"]) for m in messages if isinstance(m["content"],str)), 12000)
        self.assertNotIn("000000", str(messages))
