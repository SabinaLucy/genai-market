"""Trusted, versioned platform reference; no user-specific data."""
import json
from pathlib import Path

_REGISTRY = json.loads(Path(__file__).with_name("platform_knowledge.json").read_text(encoding="utf-8"))
_PAGES = {page["id"]: page for page in _REGISTRY["pages"]}
PLATFORM = json.dumps(_REGISTRY, ensure_ascii=False)

def platform_knowledge(page=None):
    if page is None:
        return _REGISTRY
    return _PAGES.get(page, {"error": "Unknown platform page"})

def introduction(style):
    opening = "I'm **Volarix**, an AI assistant specializing in financial intelligence, market analysis and research."
    if style == "simple":
        body = "I help you understand market fear, forecasts and financial news in everyday English."
    elif style == "detailed":
        body = "\n\n".join("**" + _PAGES[key]["name"] + ":** " + _PAGES[key]["description"] for key in _REGISTRY["core_pages"])
    elif style == "technical":
        body = "I explain VIX observations, trading-day forecasts, prediction intervals, regime probabilities, local SHAP attributions and historical analogues."
    else:
        body = "I can explain market conditions, volatility forecasts, historical trends and financial news, or help with general questions."
    return opening + "\n\n" + body + "\n\nWould you like help navigating Volarix or exploring a specific feature?"
