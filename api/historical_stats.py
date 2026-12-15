"""Read-only statistics over available completed daily VIX observations."""
from datetime import date
import numpy as np
import pandas as pd

def observed_regime(vix):
    return 'LOW' if vix < 20 else 'ELEVATED' if vix < 30 else 'CRISIS'

def historical_stats(frame, start_date, end_date):
    try:
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
        if start.isoformat() != start_date or end.isoformat() != end_date or start > end:
            raise ValueError
    except (TypeError, ValueError):
        return {"error": "Use valid YYYY-MM-DD dates in chronological order"}
    if frame is None or "vix" not in frame:
        return {"error": "Historical VIX data unavailable"}
    values = pd.to_numeric(frame["vix"], errors="coerce")
    values.index = pd.to_datetime(values.index, errors="coerce")
    values = values[values.index.notna() & np.isfinite(values) & (values > 0)].sort_index()
    values = values[~values.index.duplicated(keep="last")]
    if values.empty:
        return {"error": "Historical VIX data unavailable"}
    selected = values[(values.index.date >= start) & (values.index.date <= end)]
    result = {
        "requested_start": start_date, "requested_end": end_date,
        "dataset_start": str(values.index[0].date()), "dataset_end": str(values.index[-1].date()),
        "outside_dataset_bounds": start < values.index[0].date() or end > values.index[-1].date(),
        "observation_count": len(selected), "source": "Volarix master_df daily VIX",
        "source_url": "https://github.com/SabinaLucy/genai-market",
        "coverage_note": "Available observations only; missing dates are not inferred. Bounds do not certify completeness.",
    }
    if selected.empty:
        return {**result, "status": "no_observations"}
    first, last = float(selected.iloc[0]), float(selected.iloc[-1])
    return {**result, "status": "available",
        "first_date": str(selected.index[0].date()), "last_date": str(selected.index[-1].date()),
        "first_vix": first, "last_vix": last,
        "first_regime": observed_regime(first), "last_regime": observed_regime(last),
        "std_note": "Population standard deviation of VIX levels, not daily changes.",
        "change_note": "First to last available observation in the requested period.",
        "mean_vix": float(selected.mean()), "median_vix": float(selected.median()),
        "min_vix": float(selected.min()), "min_date": str(selected.idxmin().date()),
        "max_vix": float(selected.max()), "max_date": str(selected.idxmax().date()),
        "std_vix_population": float(selected.std(ddof=0)),
        "change_vix_points": last-first, "change_pct": (last/first-1)*100,
        "regime_counts": {"LOW": int((selected < 20).sum()), "ELEVATED": int(((selected >= 20)&(selected < 30)).sum()), "CRISIS": int((selected >= 30).sum())},
        "calendar_counts": {"green": int((selected < 20).sum()), "yellow": int(((selected >= 20)&(selected < 30)).sum()), "orange": int(((selected >= 30)&(selected < 40)).sum()), "red": int((selected >= 40).sum())},
    }
