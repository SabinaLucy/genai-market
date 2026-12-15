"""
scripts/update_master_df.py

Runs after the US market close on weekdays; backfills missing trading dates.

Updates master_df.csv with three sources — exactly matching Phase 2 ingestion:
  1. VIX         — yfinance (^VIX latest close)
  2. FRED macro  — fedfunds, cpi, unrate, gs10, indpro, m2sl (latest available)
  3. Sentiment   — NewsAPI headlines → FinBERT daily compound score

Usage:
    python scripts/update_master_df.py

Secrets needed in GitHub repo (Settings → Secrets → Actions):
    FRED_API_KEY    — from fred.stlouisfed.org/docs/api/api_key.html
    NEWSAPI_KEY     — from newsapi.org
"""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV  = ROOT / 'data' / 'processed' / 'master_df.csv'

RAW_LOG = ROOT / 'data' / 'raw' / 'market_observations.jsonl'

FRED_SERIES = {
    'fedfunds': 'FEDFUNDS',
    'cpi':      'CPIAUCSL',
    'unrate':   'UNRATE',
    'gs10':     'GS10',
    'indpro':   'INDPRO',
    'm2sl':     'M2SL',
}

# Original StandardScaler fitted through 2018-12-31 (4758 observations).
SCALER_PARAMS = {
    'fedfunds': (1.7473308112652373, 1.9485150197304044),
    'cpi': (213.4592330811265, 24.14466162661179),
    'unrate': (6.007545187053384, 1.7785383436179762),
    'gs10': (3.4847562000840693, 1.2105223537352925),
    'indpro': (96.24851345102985, 4.8412689208175195),
    'm2sl': (8848.707145859606, 2874.5437846761693),
    'sentiment': (0.04693853676520114, 0.06845296199451109),
}

def scale_feature(col, value):
    mean, scale = SCALER_PARAMS[col]
    if not np.isfinite(value):
        raise ValueError(f'Nonfinite raw feature: {col}')
    return (value - mean) / scale

def repair_raw_macro_rows(df):
    """Repair complete raw macro rows; reject ambiguous mixed-scale rows."""
    cols = list(FRED_SERIES)
    raw = df['m2sl'].between(1000, 100000)
    suspect = df['m2sl'].abs() > 100
    if (suspect & ~raw).any():
        raise RuntimeError('Unrecognized M2 scale')
    if raw.any():
        bounds = {'fedfunds': (-1, 30), 'cpi': (50, 1000),
                  'unrate': (0, 50), 'gs10': (-1, 30),
                  'indpro': (30, 300), 'm2sl': (1000, 100000)}
        for col, (lo, hi) in bounds.items():
            if not df.loc[raw, col].between(lo, hi).all():
                raise RuntimeError(f'Ambiguous raw macro row: {col}')
        for col in cols:
            mean, scale = SCALER_PARAMS[col]
            df.loc[raw, col] = (df.loc[raw, col] - mean) / scale
        print(f'Repaired {int(raw.sum())} raw macro rows')
    return df


NEWS_QUERY = (
    'stock market OR financial markets OR S&P 500 OR '
    'Federal Reserve OR inflation OR VIX OR recession OR '
    'interest rates OR Wall Street OR economy'
)
NEWS_SOURCES = (
    'reuters,bloomberg,the-wall-street-journal,financial-times,'
    'cnbc,marketwatch,business-insider'
)


# ── 1. VIX ─────────────────────────────────────────────────────────────────

def fetch_latest_vix() -> tuple[date, float]:
    import yfinance as yf
    hist = yf.Ticker('^VIX').history(period='5d')
    if hist.empty:
        raise RuntimeError('yfinance returned empty VIX history')
    return hist.index[-1].date(), float(hist['Close'].iloc[-1])


# ── 2. FRED ────────────────────────────────────────────────────────────────

def fetch_fred_values() -> dict[str, float]:
    api_key = os.getenv('FRED_API_KEY', '')
    if not api_key:
        print('  WARNING: FRED_API_KEY not set — forward-filling macro values')
        return {}
    try:
        from fredapi import Fred
        fred, out = Fred(api_key=api_key), {}
        for col, sid in FRED_SERIES.items():
            try:
                s = fred.get_series(sid).dropna()
                if not s.empty:
                    out[col] = float(s.iloc[-1])
                    print(f'  FRED {sid}: {out[col]:.4f}')
            except Exception as e:
                print(f'  FRED {sid} failed: {e}')
        return out
    except ImportError:
        print('  fredapi not installed — skipping FRED')
        return {}


# ── 3. NewsAPI + FinBERT ───────────────────────────────────────────────────

def fetch_headlines(target_date: date) -> list[str]:
    api_key = os.getenv('NEWSAPI_KEY', '')
    if not api_key:
        print('  WARNING: NEWSAPI_KEY not set — skipping news fetch')
        return []
    try:
        from newsapi import NewsApiClient
        client = NewsApiClient(api_key=api_key)
        from_dt = datetime.combine(target_date - timedelta(days=1), datetime.min.time())
        to_dt   = datetime.combine(target_date, datetime.max.time())
        resp = client.get_everything(
            q          = NEWS_QUERY,
            sources    = NEWS_SOURCES,
            language   = 'en',
            from_param = from_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            to         = to_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            sort_by    = 'publishedAt',
            page_size  = 100,
        )
        headlines = [
            a['title'] for a in resp.get('articles', [])
            if a.get('title') and a['title'] != '[Removed]'
        ]
        print(f'  NewsAPI: {len(headlines)} headlines for {target_date}')
        return headlines
    except Exception as e:
        print(f'  NewsAPI failed: {e}')
        return []


def compute_finbert_sentiment(headlines: list[str]) -> float | None:
    """
    Run ProsusAI/finbert over headlines.
    Returns compound score = mean(positive_score - negative_score),
    using both class probabilities as in the original cleaning pipeline.
    """
    if not headlines:
        return None
    try:
        from transformers import pipeline
        print(f'  Running FinBERT on {len(headlines)} headlines…')
        finbert = pipeline(
            'text-classification',
            model      = 'ProsusAI/finbert',
            tokenizer  = 'ProsusAI/finbert',
            device     = -1,        # CPU only on GitHub Actions
            truncation = True,
            max_length = 128,
            top_k = None,
        )
        scores = []
        for i in range(0, len(headlines), 32):
            batch = [h[:512] for h in headlines[i:i+32]]
            try:
                for pred in finbert(batch):
                    probs = {p['label'].lower(): float(p['score']) for p in pred}
                    scores.append(probs['positive'] - probs['negative'])
            except Exception as e:
                print(f'    batch error: {e}')
        if not scores:
            return None
        compound = float(np.mean(scores))
        print(f'  Sentiment: {compound:.6f}  (n={len(scores)})')
        return compound
    except ImportError:
        print('  transformers not installed — skipping sentiment')
        return None
    except Exception as e:
        print(f'  FinBERT error: {e}')
        return None


# ── 4. Rolling VIX features ────────────────────────────────────────────────

def recompute_rolling(df: pd.DataFrame, new_vix: float) -> dict[str, float]:
    vix = list(df['vix'].values)
    out = {}
    if 'vix_lag1'       in df.columns: out['vix_lag1']       = vix[-1]
    if 'vix_lag5'       in df.columns: out['vix_lag5']       = vix[-5]  if len(vix) >= 5  else vix[0]
    if 'vix_lag21'      in df.columns: out['vix_lag21']      = vix[-21] if len(vix) >= 21 else vix[0]
    if 'vix_roll_mean5' in df.columns:
        tail = vix[-4:] + [new_vix]
        out['vix_roll_mean5'] = float(np.mean(tail))
    if 'vix_roll_std21' in df.columns:
        tail = vix[-20:] + [new_vix]
        out['vix_roll_std21'] = float(np.std(tail, ddof=1)) if len(tail) > 1 else 0.0
    return out


# ── Main ───────────────────────────────────────────────────────────────────

def fetch_vix_history(start: date) -> pd.Series:
    """Fetch a rolling year of closes so missed workflow runs are recovered."""
    import yfinance as yf
    # A one-year reconciliation window includes the May-November 2026 gap.
    begin = min(start, date.today() - timedelta(days=370))
    hist = yf.Ticker('^VIX').history(
        start=begin.isoformat(),
        end=(date.today() + timedelta(days=1)).isoformat(),
        auto_adjust=False,
    )
    if hist.empty or 'Close' not in hist:
        raise RuntimeError('Yahoo Finance returned no VIX closing prices; refusing to overwrite CSV')
    closes = pd.to_numeric(hist['Close'], errors='coerce').dropna()
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    closes = closes[(closes > 0) & np.isfinite(closes)]
    closes = closes[~closes.index.duplicated(keep='last')].sort_index()
    now = datetime.now(ZoneInfo('America/New_York'))
    if now.hour < 17:
        closes = closes[closes.index < pd.Timestamp(now.date())]
    if closes.empty:
        raise RuntimeError('No valid VIX closes returned')
    return closes


def update_derived_features(df: pd.DataFrame, from_date: pd.Timestamp) -> pd.DataFrame:
    """Recompute dependent VIX fields from the first inserted day onward."""
    v = pd.to_numeric(df['vix'], errors='coerce')
    if v.isna().any() or (v <= 0).any():
        raise RuntimeError('Invalid VIX value in master_df; refusing to publish')
    mask = df.index >= from_date
    derived = {
        'vix_log': np.log(v),
        'vix_return': v.pct_change(),
        'vix_lag1': v.shift(1),
        'vix_lag5': v.shift(5),
        'vix_lag21': v.shift(21),
        'vix_roll_mean5': v.rolling(5).mean(),
        'vix_roll_std21': v.rolling(21).std(),
        'regime_label': pd.Series(
            np.select([v < 20, v < 30], ['LOW', 'ELEVATED'], default='CRISIS'),
            index=df.index,
        ),
    }
    for col, series in derived.items():
        if col in df.columns:
            df.loc[mask, col] = series.loc[mask]
    return df


def append_raw_observation(observation, path=None):
    path = RAW_LOG if path is None else path
    payload = json.dumps(observation, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as log:
        log.write(payload + '\n')


def collect_morning_snapshot(now):
    headlines = fetch_headlines(now.date())
    sentiment = compute_finbert_sentiment(headlines)
    append_raw_observation({
        'kind': 'morning_snapshot',
        'collected_at': now.isoformat(),
        'market_date': None,
        'macro_raw': fetch_fred_values(),
        'headlines': headlines,
        'sentiment_raw': sentiment,
        'sentiment_status': 'finbert' if sentiment is not None else 'unavailable',
    })


def main():
    print(f'=== Daily master_df reconciliation — {date.today()} ===')
    if not CSV.exists():
        raise FileNotFoundError(f'Missing dataset: {CSV}')

    df = pd.read_csv(CSV, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).normalize()
    if df.index.has_duplicates:
        raise RuntimeError('Duplicate dates in master_df; resolve before publishing')
    df = df.sort_index()
    df = repair_raw_macro_rows(df)
    original_count = len(df)
    last_date = df.index.max().date()
    print(f'Existing: {original_count} rows; latest {last_date}')

    # Reconcile historical trading days, not just the most recent close.
    closes = fetch_vix_history(last_date - timedelta(days=370))
    missing = closes.index.difference(df.index)
    # Reconcile previously captured intraday values against completed sessions.
    common = closes.index.intersection(df.index)
    corrected = common[~np.isclose(df.loc[common, 'vix'], closes.loc[common], atol=0.005, rtol=0)]
    df.loc[corrected, 'vix'] = closes.loc[corrected]
    now = datetime.now(ZoneInfo('America/New_York'))
    if now.hour < 17 and pd.Timestamp(now.date()) in df.index:
        raise RuntimeError('Existing same-day row requires reconciliation after market close')
    if len(missing):
        print(f'Backfilling {len(missing)} missing trading days, {missing.min().date()} to {missing.max().date()}')
    else:
        print('No missing VIX trading dates in reconciliation window')

    # Preserve existing macro and sentiment observations. Historical backfill
    # cannot reconstruct historical news sentiment from today's NewsAPI query.
    # Carry forward known values, and label carried sentiment explicitly.
    new_dates = []
    for dt in missing:
        prior = df.loc[df.index < dt]
        if prior.empty:
            print(f'Skipping {dt.date()}: no earlier feature row to carry forward')
            continue
        row = prior.iloc[-1].copy()
        row['vix'] = float(closes.loc[dt])
        if 'sentiment_source' in df.columns:
            row['sentiment_source'] = 'forward_fill'
        df.loc[dt] = row
        new_dates.append(dt)
    df = df.sort_index()

    # Refresh the latest observation's non-VIX features only if a new
    # trading day was added; older backfilled rows keep labeled carried data.
    raw_observation = None
    latest_market_day = closes.index.max()
    if latest_market_day in new_dates:
        print('Fetching current macro and sentiment for latest added day')
        fred_vals = fetch_fred_values()
        for col, value in fred_vals.items():
            if col in df.columns:
                df.loc[latest_market_day, col] = scale_feature(col, value)
        headlines = fetch_headlines(latest_market_day.date())
        sentiment = compute_finbert_sentiment(headlines)
        raw_observation = {'market_date': str(latest_market_day.date()),
                           'collected_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
                           'vix': float(closes.loc[latest_market_day]),
                           'macro_raw': fred_vals, 'headlines': headlines,
                           'sentiment_raw': sentiment,
                           'sentiment_status': 'finbert' if sentiment is not None else 'forward_fill'}
        if sentiment is not None and 'sentiment' in df.columns:
            df.loc[latest_market_day, 'sentiment'] = scale_feature('sentiment', sentiment)
            if 'sentiment_source' in df.columns:
                df.loc[latest_market_day, 'sentiment_source'] = 'finbert'

    if not np.isfinite(df[list(SCALER_PARAMS)].to_numpy(dtype=float)).all():
        raise RuntimeError('Nonfinite standardized features')
    if (df['m2sl'].abs() > 100).any():
        raise RuntimeError('Possible raw macro values in standardized dataset')

    # Recalculate from the earliest inserted date. Also repair the existing
    # last row, which previously copied stale log/return/regime values.
    changed_dates = new_dates + list(corrected)
    first_changed = min(changed_dates) if changed_dates else df.index.max()
    df = update_derived_features(df, first_changed)

    # Validate before replacing the on-disk dataset.
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise RuntimeError('Dataset dates are not unique and sorted')
    if len(df) < original_count:
        raise RuntimeError('Reconciliation unexpectedly removed observations')
    remaining = closes.index.difference(df.index)
    if len(remaining):
        raise RuntimeError(f'{len(remaining)} VIX dates still missing after reconciliation')
    for col in ('vix', 'vix_log', 'vix_return', 'regime_label'):
        if col in df.columns and df.loc[first_changed:, col].isna().any():
            raise RuntimeError(f'Invalid calculated field: {col}')

    # Make the run idempotent: unchanged files must not trigger HF deployments.
    tmp = CSV.with_suffix('.csv.tmp')
    df.to_csv(tmp)
    if raw_observation is not None:
        append_raw_observation(raw_observation)
    tmp.replace(CSV)
    if os.getenv('VOLARIX_MORNING_REFRESH') == 'true':
        collect_morning_snapshot(now)
    print(f'Validated and saved: {len(df)} rows (+{len(new_dates)}), latest {df.index.max().date()}')


if __name__ == '__main__':
    main()
