"""VIX-only Ridge forecasting, initialized from local historical data."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_forecasts(frame):
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Invalid forecast dates")
    v=frame["vix"].to_numpy(float)
    if len(v)<1000 or not np.isfinite(v).all() or (v<=0).any():
        raise ValueError("Invalid VIX history")
    l=np.log(v)
    x=np.array([[l[k]-l[k-j] for j in (1,2,4,9,19,39,59)]+
        [l[k],np.log(v[k-4:k+1].mean()/v[k]),
         np.log(v[k-19:k+1].mean()/v[k]),l[k-19:k+1].std(ddof=1)]
        for k in range(59,len(v))])
    out={}
    for h in (1,5,10):
        y=l[59+h:]-l[59:-h]
        xx=x[:-h]
        # Chronological calibration with a purged boundary.
        split=len(y)-252
        model=make_pipeline(StandardScaler(),Ridge(alpha=10))
        model.fit(xx[:split-h],y[:split-h])
        errors=np.abs(y[split:]-model.predict(xx[split:]))
        q=float(np.sort(errors)[min(len(errors)-1,int(np.ceil((len(errors)+1)*.9))-1)])
        # Keep the calibrated model fixed; do not refit on calibration labels.
        pred=float(v[-1]*np.exp(model.predict(x[-1:])[0]))
        out[h]={"predicted_vix":round(pred,2),"interval_lo":round(float(pred*np.exp(-q)),2),
                "interval_hi":round(float(pred*np.exp(q)),2),"confidence_pct":90,
                "hat_q_raw":round(q,4),"hat_q_clamped":False,
                "interval_status":"historical_calibration_nominal",
                "forecast_model":"ridge_vix_only"}
        if not all(np.isfinite(out[h][k]) for k in ("predicted_vix","interval_lo","interval_hi")):
            raise ValueError("Invalid Ridge forecast")
    return out
