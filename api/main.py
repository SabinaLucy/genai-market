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
import torch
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
from src.modeling import LSTMModel, VIXDataset, predict
from src.analogues import get_analogues, format_analogues_for_bulletin
from src.explainability import load_explainability_cache, get_top_drivers
from src.backtesting import run_full_backtest
from api.ask_assistant import AssistantRequest, answer as answer_assistant, attachment_from_upload
from src.bulletin_generator import (
    generate_bulletin,
    answer_financial_question,
    build_prediction_dict,
)

HF_REPO_ID = "SabinaLucy/volarix-models"
MODEL_TAG  = os.getenv("VOLARIX_MODEL_TAG", "").strip()
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    Fetch today's VIX close from Yahoo Finance.

    Uses ticker.history(period='5d') which is lightweight — no full download.
    Returns (vix_value, date_str) on success, (None, None) on any failure.
    The timeout is short so /latest stays fast even when Yahoo is slow.
    """
    try:
        ticker = yf.Ticker("^VIX")
        hist   = ticker.history(period="5d", timeout=LIVE_VIX_TIMEOUT_SECS)
        if hist.empty:
            print("  [live VIX] empty response from Yahoo Finance")
            return None, None
        vix_value = round(float(hist["Close"].iloc[-1]), 2)
        date_str  = str(hist.index[-1].date())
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
    lstm_model      : LSTMModel    = None
    lstm_config     : dict         = None
    regime_clf      : Any          = None
    regime_le       : Any          = None
    clf_feature_cols: list[str]    = None
    conformal_data  : dict         = None
    expl_cache      : dict         = None
    scaler          : Any          = None
    scaler_features : list[str]    = None
    hmm_data        : dict         = None
    master_df       : pd.DataFrame = None
    test_df         : pd.DataFrame = None
    backtest_results: dict         = None
    startup_time    : float        = None
    startup_ts      : datetime     = None
    latest_vix_date : str          = None


state   = AppState()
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
    scaler_path = hub_download("scaler.pkl")
    state.scaler = joblib.load(scaler_path)
    sf_path = hub_download("scaler_features.json")
    with open(sf_path) as f:
        state.scaler_features = json.load(f)
    print(f"  scaler           {time.time()-t:.1f}s")

    t = time.time()
    cfg_path = hub_download("lstm_config.json")
    with open(cfg_path) as f:
        state.lstm_config = json.load(f)
    state.lstm_model = LSTMModel(
        input_size  = state.lstm_config["input_size"],
        hidden_size = state.lstm_config["hidden_size"],
        num_layers  = state.lstm_config["num_layers"],
        dropout     = state.lstm_config["dropout"],
        n_horizons  = state.lstm_config["n_horizons"],
    ).to(DEVICE)
    wt_path = hub_download("lstm_model.pt")
    state.lstm_model.load_state_dict(torch.load(wt_path, map_location=DEVICE))
    state.lstm_model.eval()
    print(f"  LSTM             {time.time()-t:.1f}s  (best epoch {state.lstm_config.get('best_epoch')})")

    t = time.time()
    clf_path = hub_download("regime_classifier.pkl")
    clf_bundle = joblib.load(clf_path)
    state.regime_clf        = clf_bundle["clf"]
    state.regime_le         = clf_bundle["le"]
    state.clf_feature_cols  = clf_bundle["feature_cols"]
    print(f"  regime clf       {time.time()-t:.1f}s")

    t = time.time()
    conf_path = hub_download("conformal_intervals.pkl")
    state.conformal_data = joblib.load(conf_path)
    # FIX 2 — log raw hat_q values at startup so we can diagnose calibration issues
    for h, cm in state.conformal_data.get("conformal_models", {}).items():
        raw_q    = cm.get("hat_q", "?")
        clamped  = min(float(raw_q), HAT_Q_MAX) if isinstance(raw_q, (int, float)) else raw_q
        flag     = "  *** CLAMPED ***" if isinstance(raw_q, (int, float)) and raw_q > HAT_Q_MAX else ""
        print(f"    horizon {h:>2}d  hat_q={raw_q}  clamped_to={clamped}{flag}")
    print(f"  conformal        {time.time()-t:.1f}s  (alpha={state.conformal_data.get('alpha', 0.1)})")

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
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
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


def _lstm_predict_latest(horizon: int = 5) -> dict:
    h_idx = HORIZONS.index(horizon)
    seq   = state.master_df[FEATURE_COLS].values[-60:].astype(np.float32)
    x     = torch.tensor(seq).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out, attn_w = state.lstm_model(x)

    preds_log = out.cpu().numpy()[0]
    attn      = attn_w.cpu().numpy()[0]
    pred_vix  = float(np.exp(preds_log[h_idx]))

    conf_model = state.conformal_data["conformal_models"][horizon]
    raw_hat_q  = float(conf_model["hat_q"])

    # FIX 2 — clamp before exponentiating so the interval is always finite
    half_width = min(raw_hat_q, HAT_Q_MAX)

    pred_log = float(preds_log[h_idx])
    lo       = float(np.exp(pred_log - half_width))
    hi       = float(np.exp(pred_log + half_width))

    return {
        "predicted_vix" : round(pred_vix, 2),
        "interval_lo"   : round(lo, 2),
        "interval_hi"   : round(hi, 2),
        "interval_alpha": state.conformal_data.get("alpha", 0.1),
        "confidence_pct": round((1 - state.conformal_data.get("alpha", 0.1)) * 100),
        "attn_weights"  : attn.tolist(),
        "preds_log_all" : preds_log.tolist(),
        "hat_q_raw"     : round(raw_hat_q, 4),   # visible in /predict so you can debug calibration
        "hat_q_clamped" : half_width != raw_hat_q,
    }


def _regime_predict_latest() -> dict:
    feat_vec = state.master_df[state.clf_feature_cols].iloc[-1].values.reshape(1, -1)
    proba    = state.regime_clf.predict_proba(feat_vec)[0]
    classes  = list(state.regime_le.classes_)
    pred_cls = classes[int(np.argmax(proba))]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    return {"regime": pred_cls, "regime_probabilities": prob_map}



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

    if live_vix is not None:
        current_vix = live_vix
        date_str    = live_date
        regime_str  = _vix_to_regime(live_vix)
        data_source = "live"
    else:
        row         = state.master_df.iloc[-1]
        date_str    = str(state.master_df.index[-1].date())
        current_vix = round(float(row["vix"]), 2)
        regime_str  = str(row.get("regime_label", "ELEVATED"))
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
        "csv_date"   : state.latest_vix_date,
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
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Prediction failed: {exc}")


@app.get("/bulletin", tags=["genai"])
@limiter.limit("5/hour")
def bulletin(request: Request):
    if state.ridge_forecasts is None:
        raise HTTPException(503, "Model not loaded")
    try:
        horizon     = 5
        ridge_out = state.ridge_forecasts[horizon]
        reg_out     = _regime_predict_latest()
        feat_vec, latest_date = _get_latest_feature_vector()
        current_vix = float(state.master_df["vix"].iloc[-1])

        analogues = get_analogues(
            current_vector    = feat_vec,
            historical_df     = state.master_df,
            feature_cols      = FEATURE_COLS,
            top_n             = 3,
            current_date      = latest_date,
        )
        analogue_str = format_analogues_for_bulletin(analogues, top_n=2)

        drivers_out = get_top_drivers(
            feature_vector = feat_vec,
            current_regime = reg_out["regime"],
            horizon        = horizon,
            top_n          = 3,
            cache          = state.expl_cache,
            le             = state.regime_le,
        )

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
            "top_drivers"         : drivers_out["top_drivers"],
            "explanation_scope": "historical_regime_classifier_importance",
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

        bulletin_text = generate_bulletin(prediction_dict)

        return safe_json(_clean({
            **prediction_dict,
            **regime_payload(reg_out["regime"]),
            "bulletin"    : bulletin_text,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Bulletin generation failed: {exc}")


@app.get("/analogues", tags=["forecast"])
def analogues():
    if state.master_df is None:
        raise HTTPException(503, "Data not loaded")
    try:
        feat_vec, latest_date = _get_latest_feature_vector()
        results  = get_analogues(
            current_vector    = feat_vec,
            historical_df     = state.master_df,
            feature_cols      = FEATURE_COLS,
            top_n             = 3,
            current_date      = latest_date,
        )
        enriched = []
        for a in results:
            r = a.get("regime", "ELEVATED")
            enriched.append({**a, **regime_payload(r)})
        return safe_json(_clean({
            "query_date": str(latest_date.date()),
            "analogues" : enriched,
            "similarity_method": "unweighted_cosine",
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Analogue search failed: {exc}")


@app.get("/shap", tags=["explainability"])
def shap():
    if state.expl_cache is None:
        raise HTTPException(503, "Explainability cache not loaded")
    try:
        feat_vec, _ = _get_latest_feature_vector()
        reg_out     = _regime_predict_latest()
        drivers     = get_top_drivers(
            feature_vector = feat_vec,
            current_regime = reg_out["regime"],
            horizon        = 5,
            top_n          = 5,
            cache          = state.expl_cache,
            le             = state.regime_le,
        )
        return safe_json(_clean({
            "date"         : state.latest_vix_date,
            **regime_payload(reg_out["regime"]),
            "top_drivers"  : drivers["top_drivers"],
            "explanation_scope": "historical_regime_classifier_importance",
            "stability_rho": drivers.get("stability_rho"),
            "granger_sig"  : drivers.get("granger_sig", []),
        }))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"SHAP retrieval failed: {exc}")


@app.post("/ask", tags=["genai"])
@limiter.limit("5/hour")
def ask(request: Request, body: AssistantRequest):
    return safe_json({"question": body.question, "answer": answer_assistant(body)})


@app.post("/ask/upload", tags=["genai"])
@limiter.limit("5/hour")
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
    return safe_json({"question": question, "answer": answer_assistant(body, attachment)})


# Headlines cache — refreshes every hour to protect NewsAPI free tier (100 req/day)
_headlines_cache: dict = {"data": [], "timestamp": 0.0}

# Read-only historical VIX series for interactive dashboard charts.
# The same dataset is loaded for model inference at startup.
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
          "q"        : "stock market OR VIX OR Federal Reserve OR inflation OR S&P 500",
          "language" : "en",
          "sortBy"   : "publishedAt",
          "pageSize" : 6,
          "apiKey"   : api_key,
        }
        resp = httpx.get("https://newsapi.org/v2/everything", params=params, timeout=10)
        articles = resp.json().get("articles", [])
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
