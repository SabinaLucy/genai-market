"""Conservative prepaid-call reservation ledger. Requires persistent storage in production."""
import os
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from fastapi import HTTPException

# USD millionths; conservative configured ceiling, not provider billing reconciliation.
MONTHLY_LIMIT = 4_000_000
RATES = {"claude-haiku-4-5": (1, 5), "claude-haiku-4-5-20251001": (1, 5)}

def reserve(path, month, amount):
    if not path or not os.path.isabs(path) or amount <= 0:
        raise HTTPException(503, "AI spending protection is unavailable.")
    try:
        with sqlite3.connect(path, timeout=5) as db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (month TEXT PRIMARY KEY, reserved INTEGER NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT reserved FROM usage WHERE month=?", (month,)).fetchone()
            used = row[0] if row else 0
            if used + amount > MONTHLY_LIMIT:
                raise HTTPException(503, "Monthly AI budget reached. Market data and forecasts remain available.")
            db.execute("INSERT INTO usage VALUES (?, ?) ON CONFLICT(month) DO UPDATE SET reserved=excluded.reserved", (month, used+amount))
    except sqlite3.Error:
        raise HTTPException(503, "AI spending protection is unavailable.")

class BudgetedMessages:
    def __init__(self, messages):
        self._messages = messages

    def create(self, **kwargs):
        rates = RATES.get(kwargs.get("model"))
        if rates is None:
            raise HTTPException(503, "AI model is not configured for the spending limit.")
        path = os.getenv("VOLARIX_BUDGET_DB")
        if not path or not os.path.isabs(path):
            raise HTTPException(503, "AI spending protection is unavailable.")
        count_args = {k: v for k,v in kwargs.items() if k in ("model","system","messages","tools")}
        count = self._messages.count_tokens(**count_args).input_tokens
        # Reserve extra input headroom; never refund failed or unused reservations.
        amount = (count * 2 + 1024) * rates[0] + kwargs["max_tokens"] * rates[1]
        month = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m")
        reserve(path, month, amount)
        return self._messages.create(**kwargs)

class BudgetedClient:
    def __init__(self, client):
        self.messages = BudgetedMessages(client.messages)
