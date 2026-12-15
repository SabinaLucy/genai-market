"""Translate provider billing failures without exposing private billing details."""
from fastapi import HTTPException

def is_billing_error(exc):
    status = getattr(exc, "status_code", None)
    message = str(exc).casefold()
    return status == 402 or (status in (400, 403, 429) and any(
        phrase in message for phrase in ("credit balance", "insufficient credit", "spend limit", "spending limit", "billing limit", "usage limit", "payment required")
    ))

class BudgetedMessages:
    def __init__(self, messages):
        self._messages = messages

    def create(self, **kwargs):
        try:
            return self._messages.create(**kwargs)
        except Exception as exc:
            if is_billing_error(exc):
                raise HTTPException(503, "AI responses are temporarily unavailable. Market data and forecasts remain available.") from None
            raise

class BudgetedClient:
    """Provider enforces prepaid credits and organization spending cap."""
    def __init__(self, client):
        self.messages = BudgetedMessages(client.messages)
