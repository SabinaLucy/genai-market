import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from src.ai_budget import reserve, BudgetedClient, MONTHLY_LIMIT

class BudgetTests(unittest.TestCase):
    def test_persistence_and_month_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "budget.db")
            reserve(path, "2026-12", MONTHLY_LIMIT-1)
            reserve(path, "2026-12", 1)
            with self.assertRaises(HTTPException):
                reserve(path, "2026-12", 1)
            reserve(path, "2027-01", MONTHLY_LIMIT)

    def test_fail_closed(self):
        raw = MagicMock()
        client = BudgetedClient(raw)
        with patch.dict(os.environ, {"VOLARIX_BUDGET_DB": ""}):
            with self.assertRaises(HTTPException):
                client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=[])
        raw.messages.create.assert_not_called()

    def test_shared_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "budget.db")
            raw = MagicMock()
            raw.messages.count_tokens.return_value.input_tokens = 1000
            with patch.dict(os.environ, {"VOLARIX_BUDGET_DB": path}):
                for _ in range(2):
                    BudgetedClient(raw).messages.create(model="claude-haiku-4-5", max_tokens=100, messages=[])
                self.assertEqual(raw.messages.create.call_count, 2)
                with self.assertRaises(HTTPException):
                    BudgetedClient(raw).messages.create(model="unknown", max_tokens=100, messages=[])
