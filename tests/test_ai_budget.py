import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from src.ai_budget import BudgetedClient

class ProviderError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status_code = status

class BudgetTests(unittest.TestCase):
    def test_no_storage_or_token_count_required(self):
        raw = MagicMock()
        with patch.dict("os.environ", {}, clear=True):
            result = BudgetedClient(raw).messages.create(model="claude-haiku-4-5", max_tokens=100, messages=[])
        self.assertIs(result, raw.messages.create.return_value)
        raw.messages.create.assert_called_once()
        raw.messages.count_tokens.assert_not_called()

    def test_billing_failures_are_safe(self):
        for status, message in [(400, "credit balance too low"), (429, "monthly spending limit reached"), (402, "private billing information")]:
            with self.subTest(status=status):
                raw = MagicMock()
                raw.messages.create.side_effect = ProviderError(status, message)
                with self.assertRaises(HTTPException) as error:
                    BudgetedClient(raw).messages.create()
                self.assertEqual(error.exception.status_code, 503)
                self.assertNotIn(message, error.exception.detail)
                raw.messages.create.assert_called_once()

    def test_ordinary_rate_limit_preserved(self):
        raw = MagicMock()
        raw.messages.create.side_effect = ProviderError(429, "Too many requests")
        with self.assertRaises(ProviderError):
            BudgetedClient(raw).messages.create()
