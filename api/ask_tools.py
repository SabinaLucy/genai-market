"""Bounded read-only tool execution for Ask Volarix."""
import json

TOOLS = [
    {"name": name, "description": description, "input_schema": schema}
    for name, description, schema in [
        ("market_snapshot", "Latest available VIX observation, date, source and observed regime.", {"type":"object","properties":{},"additionalProperties":False}),
        ("forecast", "Actual Volarix forecast and calibrated interval for one supported horizon. Call for each requested horizon.", {"type":"object","properties":{"horizon":{"type":"integer","enum":[1,5,10]}},"required":["horizon"],"additionalProperties":False}),
        ("headlines", "Latest available financial headlines, dates and source URLs; not full articles.", {"type":"object","properties":{},"additionalProperties":False}),
        ("bulletin", "Current bulletin for the latest completed daily observation; generated on demand if absent.", {"type":"object","properties":{},"additionalProperties":False}),
        ("analogues", "Historical VIX pattern comparisons with observed 1, 5 and 10 trading-day outcomes and feature gaps; not forecasts.", {"type":"object","properties":{},"additionalProperties":False}),
        ("drivers", "Local five-day regime classifier SHAP in raw margin units when available; historical importance separately; not causal or Ridge attribution.", {"type":"object","properties":{},"additionalProperties":False}),
        ("history", "Historical VIX observations.", {"type":"object","properties":{"range":{"type":"string","enum":["7D","30D","90D","1Y"]}},"required":["range"],"additionalProperties":False}),
        ("backtest", "Historical strategy evaluation, not future returns.", {"type":"object","properties":{},"additionalProperties":False}),
    ]
]

PLATFORM = """Volarix is an educational portfolio project, not a trading service.
Overview presents market conditions and forecasts. Regime Analysis explains market stress,
historical comparisons and regime drivers. Market Explorer explores historical VIX data
and compares periods. Ask Volarix answers questions and supports image and PDF uploads.
My Workspace organizes personal research widgets. The redesign removes Research Lab.
Interface availability may vary by deployed version. Do not invent controls or saved user data.
Public project: https://github.com/SabinaLucy/genai-market
Developer portfolio: https://sabinabimbi.dev
VIX regimes based on observed VIX thresholds: LOW below 20, ELEVATED from 20 to below 30,
CRISIS at 30 or above. Forecast classifier output can differ from latest observed regime.
Forecast horizons are 1, 5 and 10 days; distinguish forecast origin from latest observation.
"""

def execute(name, arguments, services):
    if name not in services or not isinstance(arguments, dict):
        return {"error": "Tool unavailable"}
    if name == "forecast":
        if set(arguments) != {"horizon"} or type(arguments["horizon"]) is not int or arguments["horizon"] not in (1,5,10):
            return {"error": "Unsupported horizon"}
    elif name == "history":
        if set(arguments) != {"range"} or arguments["range"] not in ("7D","30D","90D","1Y"):
            return {"error": "Unsupported range"}
    elif arguments:
        return {"error": "Unexpected arguments"}
    try:
        result = services[name](**arguments)
        if hasattr(result, "body"):
            result = json.loads(result.body)
        if isinstance(result, dict):
            result = {k:v for k,v in result.items() if k not in ("forecast_model","hat_q_raw","hat_q_clamped")}
        return result
    except Exception:
        return {"error": "Requested data is temporarily unavailable"}

def generate(client, model, system, messages, max_tokens, services):
    # At most three tool rounds and eight executions per user request.
    remaining = 8
    cache = {}
    for _ in range(3):
        result = client.messages.create(model=model, system=system, messages=messages,
                                        max_tokens=max_tokens, tools=TOOLS)
        calls = [b for b in result.content if b.type == "tool_use"]
        if not calls:
            return result
        messages.append({"role":"assistant","content":result.content})
        outputs = []
        for call in calls:
            key = (call.name, json.dumps(call.input, sort_keys=True))
            if key not in cache:
                if remaining > 0:
                    remaining -= 1
                    cache[key] = execute(call.name, call.input, services)
                else:
                    cache[key] = {"error":"Tool budget exhausted"}
            outputs.append({"type":"tool_result","tool_use_id":call.id,
                            "content":json.dumps(cache[key], ensure_ascii=False, default=str)})
        messages.append({"role":"user","content":outputs})
    return client.messages.create(model=model, system=system + "\nTool budget ended. Answer only from available evidence.",
                                  messages=messages, max_tokens=max_tokens)
