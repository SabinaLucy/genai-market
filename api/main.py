from __future__ import annotations

import json
import math
import os
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ridge_forecast import fit_forecasts
from src.analogues import get_vix_analogues, format_analogues_for_bulletin
from src.explainability import load_explainability_cache, get_top_drivers, classifier_snapshot, local_regime_drivers
from src.backtesting import run_full_backtest
from api.ask_assistant import AssistantRequest, answer as answer_assistant, attachment_from_upload
from src.bulletin_generator import (
    generate_bulletin,
    answer_financial_question,
    build_prediction_dict,
)

HF_REPO_ID = "SabinaLucy/volarix-models"
MODEL_TAG  = os.getenv("VOLARIX_MODEL_TAG", "").strip()
DEVICE = "cpu"
VAL_END    = "2021-12-31"

FEATURE_COLS = [
    "vix_lag1", "vix_lag5", "vix_lag21",
    "vix_roll_mean5", "vix_roll_std21",
    "fedfunds", "cpi", "unrate", "gs10", "indpro", "m2sl",
    "sentiment",
]

HORIZONS = [1, 5, 10]

REGIME_META = {
    "LOW"      : {"label": "[STABLE]", "hex": "#16A34A", "tailwind": "bg-green-600"},
    "ELEVATED" : {"label": "[WATCH]",  "hex": "#D97706", "tailwind": "bg-amber-600"},
    "CRISIS"   : {"label": "[ALERT]",  "hex": "#DC2626", "tailwind": "bg-red-600"},
}

# Seconds to wait for a live VIX fetch before falling back to CSV value.
LIVE_VIX_TIMEOUT_SECS = 5


# Clamp hat_q so conformal intervals never explode.
# exp(log_vix +/- 1.5) is already a very wide interval (~4.5x the predicted VIX).
# Calibrated hat_q should be well below 0.5 — anything above 1.5 is a bug.
HAT_Q_MAX = 1.5



# JSON helpers

class SafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(content, default=self._default, allow_nan=False).encode("utf-8")

    @staticmethod
    def _default(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
           return str(obj.date())
        if hasattr(obj, 'isoformat'):
           return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def safe_json(content: dict, status_code: int = 200) -> SafeJSONResponse:
    return SafeJSONResponse(content=content, status_code=status_code)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if hasattr(obj, 'isoformat'):
        return str(obj)
    return obj


def regime_payload(regime: str) -> dict:
    meta = REGIME_META.get(regime, REGIME_META["ELEVATED"])
    return {
        "regime"         : regime,
        "regime_label"   : meta["label"],
        "regime_color"   : meta["hex"],
        "regime_tailwind": meta["tailwind"],
    }


def hub_download(filename: str) -> str:
    subfolder = MODEL_TAG if MODEL_TAG else None
    return hf_hub_download(
        repo_id   = HF_REPO_ID,
        filename  = filename,
        subfolder = subfolder,
        repo_type = "model",
        token     = os.getenv("HF_TOKEN"),
    )



#  Live VIX fetch helper

def _fetch_live_vix() -> tuple[float | None, str | None]:
    """
    Fetch the latest available intraday VIX observation from Yahoo Finance.

    Uses one-minute observations; provider delays may apply.
    Returns (vix_value, date_str) on success, (None, None) on any failure.
    The timeout is short so /latest stays fast even when Yahoo is slow.
    """
    try:
        ticker = yf.Ticker("^VIX")
        hist   = ticker.history(period="5d", interval="1m", timeout=LIVE_VIX_TIMEOUT_SECS)
        if hist.empty:
            print("  [live VIX] empty response from Yahoo Finance")
            return None, None
        close = hist["Close"].dropna().sort_index()
        if close.empty:
            return None, None
        vix_value = round(float(close.iloc[-1]), 2)
        if not np.isfinite(vix_value) or vix_value <= 0:
            return None, None
        date_str = close.index[-1].isoformat()
        print(f"  [live VIX] {vix_value} on {date_str}")
        return vix_value, date_str
    except Exception as exc:
        print(f"  [live VIX] fetch failed — {exc}")
        return None, None


def _vix_to_regime(vix: float) -> str:
    """Derive regime from VIX value using the Phase 1 thresholds."""
    if vix < 20:
        return "LOW"
    if vix < 30:
        return "ELEVATED"
    return "CRISIS"


# App state

class AppState:
    ridge_forecasts: dict = None
    regime_clf      : Any          = None
    regime_le       : Any          = None
    clf_feature_cols: list[str]    = None
    expl_cache      : dict         = None
    hmm_data        : dict         = None
    master_df       : pd.DataFrame = None
    test_df         : pd.DataFrame = None
    backtest_results: dict         = None
    startup_time    : float        = None
    startup_ts      : datetime     = None
    latest_vix_date : str          = None


state   = AppState()
_latest_bulletin = None
limiter = Limiter(key_func=get_remote_address)



# Lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    t_total = time.time()
    print("=" * 60)
    print("Volarix API — starting up")
    print(f"Device : {DEVICE}")
    print(f"Tag    : {MODEL_TAG or '(none)'}")
    print("=" * 60)

    t = time.time()
    state.master_df = pd.read_csv(
        "data/processed/master_df.csv", index_col="date", parse_dates=True
    )
    state.ridge_forecasts = fit_forecasts(state.master_df)
    test_mask = state.master_df.index > VAL_END
    state.test_df = state.master_df[test_mask].copy()
    state.latest_vix_date = str(state.master_df.index[-1].date())
    print(f"  master_df        {time.time()-t:.1f}s  ({len(state.master_df)} rows)")

    t = time.time()
    clf_path = hub_download("regime_classifier.pkl")
    clf_bundle = joblib.load(clf_path)
    state.regime_clf        = clf_bundle["clf"]
    state.regime_le         = clf_bundle["le"]
    state.clf_feature_cols  = clf_bundle["feature_cols"]
    print(f"  regime clf       {time.time()-t:.1f}s")

    t = time.time()
    expl_path = hub_download("explainability_cache.pkl")
    state.expl_cache = joblib.load(expl_path)
    print(f"  explainability   {time.time()-t:.1f}s")

    t = time.time()
    try:
        hmm_path = hub_download("hmm_regime.pkl")
        state.hmm_data = joblib.load(hmm_path)
        print(f"  HMM              {time.time()-t:.1f}s")
    except Exception as hmm_exc:
        print(f"  HMM              SKIPPED ({hmm_exc})")

    # FIX 3 — backtest SPY download wrapped in retry with exponential backoff
    t = time.time()
    try:
        regime_signal = pd.Series(
            state.regime_clf.predict(state.test_df[state.clf_feature_cols].values),
            index=state.test_df.index,
        )
        regime_signal = regime_signal.map(
            dict(enumerate(state.regime_le.classes_))
        ).fillna("LOW")
        state.backtest_results = run_full_backtest(
            test_df       = state.test_df,
            regime_signal = regime_signal,
            val_end       = VAL_END,
        )
        state.backtest_results = {
            k: v for k, v in state.backtest_results.items()
            if not isinstance(v, pd.DataFrame)
        }
        print(f"  backtest         {time.time()-t:.1f}s  ✓")
    except Exception as exc:
        print(f"  backtest         FAILED ({exc})")
        state.backtest_results = None

    state.startup_time = time.time() - t_total
    state.startup_ts   = datetime.now(timezone.utc)
    print("=" * 60)
    print(f"Startup complete in {state.startup_time:.1f}s")
    print("=" * 60)

    yield

    print("Volarix API — shutting down")



# App init

app = FastAPI(
    title       = "Volarix — Financial Market Stress Intelligence",
    description = "VIX forecasting and market stress intelligence",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.state.limiter = limiter
def friendly_rate_limit(request: Request, exc: RateLimitExceeded):
    if request.url.path in ("/ask", "/ask/upload"):
        return JSONResponse(status_code=429, content={"detail": "You've reached the 10-request hourly limit for Volarix. Please try again when your limit resets."})
    return _rate_limit_exceeded_handler(request, exc)

app.add_exception_handler(RateLimitExceeded, friendly_rate_limit)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = False,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)



# Request models


class PredictRequest(BaseModel):
    horizon: int = 5

class AskRequest(BaseModel):
    question        : str
    bulletin_context: Optional[str] = None



# Inference helpers


def _get_latest_feature_vector() -> tuple[np.ndarray, pd.Timestamp]:
    latest_row  = state.master_df.iloc[-1]
    latest_date = state.master_df.index[-1]
    return latest_row[FEATURE_COLS].values.astype(np.float32), latest_date


def _regime_predict_latest() -> dict:
    _, classes, proba = classifier_snapshot(state.regime_clf, state.regime_le, state.clf_feature_cols, state.master_df.iloc[-1])
    pred_cls = classes[int(np.argmax(proba))]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    return {"regime": pred_cls, "regime_probabilities": prob_map,
            "regime_horizon_trading_days": 5,
            "regime_probability_scope": "five_trading_day_target_regime",
            "regime_probability_calibrated": False,
            "observed_regime": _vix_to_regime(float(state.master_df["vix"].iloc[-1]))}



# Endpoints

@app.get("/", include_in_schema=False)
def root():
    """Redirect bare URL to interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["meta"])
def health():
    uptime = (
        round((datetime.now(timezone.utc) - state.startup_ts).total_seconds())
        if state.startup_ts else None
    )
    return safe_json({
        "status"         : "ok",
        "models_loaded"  : state.ridge_forecasts is not None,
        "forecast_model": "ridge_vix_only",
        "latest_vix_date": state.latest_vix_date,
        "uptime_seconds" : uptime,
        "startup_seconds": round(state.startup_time, 1) if state.startup_time else None,
        "device"         : str(DEVICE),
        "model_tag"      : MODEL_TAG or "default",
    })


@app.get("/models", tags=["meta"])
def models_meta():
    if state.ridge_forecasts is None:
        raise HTTPException(503, "Models not yet loaded")
    return safe_json({
        "forecast_model": "ridge_vix_only",
        "features" : FEATURE_COLS,
        "horizons" : HORIZONS,
        "repo_id"  : HF_REPO_ID,
        "model_tag": MODEL_TAG or "default",
    })


@app.get("/latest", tags=["data"])
def latest(response: Response):
    """
    Returns the most recent VIX value and regime classification.

    """
    if state.master_df is None:
        raise HTTPException(503, "Data not loaded")

    live_vix, live_date = _fetch_live_vix()

    csv_date = str(state.master_df.index[-1].date())
    if live_vix is not None and live_date and live_date[:10] >= csv_date:
        current_vix = live_vix
        date_str    = live_date[:10]
        regime_str  = _vix_to_regime(live_vix)
        data_source = "live"
    else:
        row         = state.master_df.iloc[-1]
        date_str    = str(state.master_df.index[-1].date())
        current_vix = round(float(row["vix"]), 2)
        regime_str  = _vix_to_regime(current_vix)
        data_source = "csv_fallback"

    response.headers["Cache-Control"] = "public, max-age=60"
    response.headers["Last-Modified"] = datetime.now(timezone.utc).strftime(
        "%a, %d %b %Y %H:%M:%S GMT"
    )

    return safe_json({
        "date"       : date_str,
        "vix"        : current_vix,
        "vix_log"    : round(float(np.log(current_vix)), 4),
        **regime_payload(regime_str),
        "sentiment"  : round(float(state.master_df["sentiment"].iloc[-1]), 4),
        "data_source": data_source,
        "vix_observation_timestamp": live_date if data_source == "live" else None,
        "vix_data_frequency": "intraday" if data_source == "live" else "daily_close",
        "vix_realtime_guaranteed": False,
        "csv_date"   : state.latest_vix_date,
        "forecast_origin_vix": round(float(state.master_df["vix"].iloc[-1]),2),
    })


@app.post("/predict", tags=["forecast"])
def predict_endpoint(req: PredictRequest):
    if req.horizon not in HORIZONS:
        raise HTTPException(400, f"horizon must be one of {HORIZONS}")
    if state.ridge_forecasts is None:
        raise HTTPException(503, "Model not loaded")
    try:
        ridge_out = state.ridge_forecasts[req.horizon]
        regime_out  = _regime_predict_latest()
        _, latest_date = _get_latest_feature_vector()
        current_vix = float(state.master_df["vix"].iloc[-1])
        direction   = (
            "up"   if ridge_out["predicted_vix"] > current_vix else
            "down" if ridge_out["predicted_vix"] < current_vix else
            "flat"
        )
        return safe_json(_clean({
            "date"                : str(latest_date.date()),
            "horizon_days"        : req.horizon,
            "current_vix"         : round(current_vix, 2),
            "predicted_vix"       : ridge_out["predicted_vix"],
            "forecast_model": "ridge_vix_only",
            "interval_status": ridge_out["interval_status"],
            "direction"           : direction,
            "interval_lo"         : ridge_out["interval_lo"],
            "interval_hi"         : ridge_out["interval_hi"],
            "confidence_pct"      : ridge_out["confidence_pct"],
            "hat_q_raw"           : ridge_out["hat_q_raw"],
            "hat_q_clamped"       : ridge_out["hat_q_clamped"],
            **regime_payload(regime_out["regime"]),
            "regime_probabilities": regime_out["regime_probabilities"],
            "regime_horizon_trading_days": 5,
            "regime_probability_scope": "five_trading_day_target_regime",
            "regime_probability_calibrated": False,
            "observed_regime": regime_out["observed_regime"],
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Prediction failed: {exc}")


@app.get("/bulletin", tags=["genai"])
@limiter.limit("5/hour")
def bulletin(request: Request):
    return safe_json(_build_current_bulletin())


def _build_current_bulletin():
    if state.ridge_forecasts is None:
        raise HTTPException(503, "Model not loaded")
    try:
        horizon     = 5
        ridge_out = state.ridge_forecasts[horizon]
        reg_out     = _regime_predict_latest()
        feat_vec, latest_date = _get_latest_feature_vector()
        current_vix = float(state.master_df["vix"].iloc[-1])

        analogues = get_vix_analogues(state.master_df, latest_date, top_n=3)
        analogue_str = format_analogues_for_bulletin(analogues, top_n=2)

        drivers_out = _local_explanation(3)

        prediction_dict = {
            "date"                : str(latest_date.date()),
            "horizon_days"        : horizon,
            "current_vix"         : round(current_vix, 2),
            "predicted_vix"       : ridge_out["predicted_vix"],
            "forecast_model": "ridge_vix_only",
            "interval_status": ridge_out["interval_status"],
            "interval_lo"         : ridge_out["interval_lo"],
            "interval_hi"         : ridge_out["interval_hi"],
            "confidence_pct"      : ridge_out["confidence_pct"],
            "regime"              : reg_out["regime"],
            "regime_probabilities": reg_out["regime_probabilities"],
            "regime_horizon_trading_days": 5,
            "regime_probability_scope": "five_trading_day_target_regime",
            "regime_probability_calibrated": False,
            "observed_regime": reg_out["observed_regime"],
            **drivers_out,
            "week_of": str(latest_date.date()),
            "horizon": horizon,
            "ci_lower": ridge_out["interval_lo"],
            "ci_upper": ridge_out["interval_hi"],
            "ci_coverage": ridge_out["confidence_pct"] / 100,
            "regime_proba": reg_out["regime_probabilities"],
            "analogue_str"        : analogue_str,
            "analogues"           : analogues,
            "sentiment"           : round(float(state.master_df["sentiment"].iloc[-1]), 4),
        }

        global _latest_bulletin
        if _latest_bulletin and _latest_bulletin.get("date") == prediction_dict["date"]:
            return _latest_bulletin
        bulletin_text = generate_bulletin(prediction_dict)
        _latest_bulletin = _clean({
            **prediction_dict,
            **regime_payload(reg_out["regime"]),
            "bulletin"    : bulletin_text,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })
        return _latest_bulletin
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(500, "Bulletin generation failed")


@app.get("/analogues", tags=["forecast"])
def analogues():
    if state.master_df is None:
        raise HTTPException(503, "Data not loaded")
    try:
        feat_vec, latest_date = _get_latest_feature_vector()
        results  = get_vix_analogues(state.master_df, latest_date, top_n=3)
        enriched = []
        for a in results:
            r = a.get("regime", "ELEVATED")
            enriched.append({**a, **regime_payload(r)})
        return safe_json(_clean({
            "query_date": str(latest_date.date()),
            "analogues" : enriched,
            "similarity_method": "standardized_vix_distance",
            "similarity_definition": "1 / (1 + standardized RMS distance); not a probability",
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Analogue search failed: {exc}")



def _local_explanation(top_n):
    try:
        return local_regime_drivers(state.regime_clf, state.regime_le,
                                    state.clf_feature_cols, state.master_df.iloc[-1], top_n)
    except Exception:
        traceback.print_exc()
        return {"top_drivers": [], "explanation_status": "unavailable",
                "explanation_scope": "local_regime_classifier_margin",
                "explanation_is_local": False, "explanation_horizon_trading_days": 5}

@app.get("/shap", tags=["explainability"])
def shap():
    if state.master_df is None:
        raise HTTPException(503, "Data not loaded")
    try:
        feat_vec, _ = _get_latest_feature_vector()
        reg_out     = _regime_predict_latest()
        drivers = _local_explanation(5)
        historical = None
        if state.expl_cache is not None:
            try:
                historical = get_top_drivers(feat_vec, reg_out["regime"], 5, 5,
                                             state.expl_cache, state.regime_le)
            except Exception:
                traceback.print_exc()
        return safe_json(_clean({
            "date"         : state.latest_vix_date,
            **regime_payload(reg_out["regime"]),
            **reg_out,
            **drivers,
            "historical_importance": historical,
            "stability_rho": None,
            "granger_sig": historical.get("granger_sig", []) if historical else [],
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"SHAP retrieval failed: {exc}")


def _assistant_services():
    from api.historical_stats import historical_stats
    return {
        "historical_stats": lambda start_date, end_date: historical_stats(state.master_df, start_date, end_date),
        "market_snapshot": lambda: latest(Response()),
        "forecast": lambda horizon: predict_endpoint(PredictRequest(horizon=horizon)),
        "headlines": get_headlines,
        "bulletin": _build_current_bulletin,
        "analogues": analogues,
        "drivers": shap,
        "history": lambda range: vix_history(range),
        "backtest": backtest,
    }


@app.post("/ask", tags=["genai"])
@limiter.shared_limit("10/hour", scope="volarix_assistant")
def ask(request: Request, body: AssistantRequest):
    return safe_json({"question": body.question, "answer": answer_assistant(body, services=_assistant_services())})


@app.post("/ask/upload", tags=["genai"])
@limiter.shared_limit("10/hour", scope="volarix_assistant")
async def ask_upload(
    request: Request,
    file: UploadFile = File(...),
    question: str = Form(...),
    bulletin_context: str = Form(""),
    history: str = Form("[]"),
    response_style: str = Form("auto"),
):
    import json as _json
    try:
        turns = _json.loads(history)
        body = AssistantRequest(question=question, bulletin_context=bulletin_context,
                                history=turns, response_style=response_style)
    except (ValueError, TypeError):
        raise HTTPException(422, "Invalid chat history or question")
    if file.content_type not in ("image/png", "image/jpeg", "image/webp", "image/gif", "application/pdf"):
        raise HTTPException(415, "Supported files: PNG, JPEG, WebP, GIF, PDF")
    limit = 10 * 1024 * 1024 if file.content_type == "application/pdf" else 5 * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "File too large")
    attachment = attachment_from_upload(file.filename or "", file.content_type, data)
    from starlette.concurrency import run_in_threadpool
    answer = await run_in_threadpool(answer_assistant, body, attachment, _assistant_services())
    return safe_json({"question": question, "answer": answer})


# Headlines cache — refreshes every hour to protect NewsAPI free tier (100 req/day)
@app.get("/vix/history", tags=["data"])
def vix_history(range: str = "30D"):
    periods = {"7D": 7, "30D": 30, "90D": 90, "1Y": 365}
    days = periods.get(range.upper(), 30)
    if state.master_df is None or "vix" not in state.master_df.columns:
        raise HTTPException(503, "Historical VIX data unavailable")
    df = state.master_df[["vix"]].dropna().sort_index()
    if df.empty:
        return safe_json({"range": range.upper(), "observations": [], "source": "master_df"})
    cutoff = df.index[-1] - pd.Timedelta(days=days)
    subset = df.loc[df.index >= cutoff]
    return safe_json({
        "range": range.upper(),
        "observations": [
            {"date": str(idx.date()), "vix": round(float(val), 2)}
            for idx, val in subset["vix"].items()
        ],
        "source": "master_df",
        "last_observation": str(df.index[-1].date()),
    })


_headlines_cache: dict = {"data": [], "timestamp": 0.0}

@app.get("/headlines", tags=["data"])
def get_headlines():
    """Fetch today's top financial headlines from NewsAPI with 1-hour cache."""
    global _headlines_cache

    # Return cached data if less than 1 hour old
    if time.time() - _headlines_cache["timestamp"] < 3600 and _headlines_cache["data"]:
        return safe_json({"headlines": _headlines_cache["data"], "cached": True})

    api_key = os.getenv("NEWSAPI_KEY", "")
    if not api_key:
        return safe_json({"headlines": [], "error": "NewsAPI key not configured"})

    try:
        import httpx
        from datetime import date
        today = date.today().isoformat()
        params = {
          "q"        : '"stock market" OR VIX OR "Federal Reserve" OR inflation OR "S&P 500" OR "Treasury yields" OR "Wall Street"',
          "language" : "en",
          "sortBy"   : "publishedAt",
          "pageSize" : 50,
          "apiKey"   : api_key,
        }
        resp = httpx.get("https://newsapi.org/v2/everything", params=params, timeout=10)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        from api.news_relevance import relevant_articles
        articles = relevant_articles(articles)
        headlines = [
            {
                "title"      : a["title"],
                "source"     : a["source"]["name"],
                "url"        : a["url"],
                "publishedAt": a["publishedAt"],
                "image_url"  : a.get("urlToImage"),
                "description": a.get("description"),
            }
            for a in articles
            if a.get("title") and a["title"] != "[Removed]"
        ][:6]
        _headlines_cache = {"data": headlines, "timestamp": time.time()}
        return safe_json({"headlines": headlines, "cached": False})
    except Exception as exc:
        traceback.print_exc()
        return safe_json({"headlines": [], "error": str(exc)})

@app.get("/backtest", tags=["backtest"])
def backtest():
    if state.backtest_results is None:
        raise HTTPException(503, "Backtest results unavailable")
    return safe_json(_clean({
        "test_period_start": str(state.test_df.index[0].date()),
        "test_period_end"  : str(state.test_df.index[-1].date()),
        "transaction_cost" : 0.0005,
        "risk_free_rate"   : 0.04,
        **state.backtest_results,
    }))
