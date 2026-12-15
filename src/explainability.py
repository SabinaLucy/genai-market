from __future__ import annotations

import numpy  as np
import pandas as pd
import joblib


REGIME_ORDER = ["LOW", "ELEVATED", "CRISIS"]
GRANGER_LAGS = [1, 5, 10, 21]


def infer_direction(feature_name: str, feature_value: float, feature_mean: float) -> str:
    """Return human-readable direction of a feature relative to its historical mean."""
    delta = feature_value - feature_mean
    if abs(delta) < 0.05 * abs(feature_mean + 1e-8):
        return "neutral"
    if "sentiment" in feature_name:
        return "negative" if feature_value < 0 else "positive"
    return "elevated" if delta > 0 else "depressed"


def load_explainability_cache(cache_path: str) -> dict:
    """Load pre-computed SHAP and permutation importance arrays from disk."""
    return joblib.load(cache_path)


def get_top_drivers(
    feature_vector : np.ndarray,
    current_regime : str,
    horizon        : int  = 5,
    top_n          : int  = 3,
    cache          : dict = None,
    le             = None,
) -> dict:
    """
    Return the top feature drivers for a given prediction context.

    Reports historical class-specific XGBoost SHAP importance, not Ridge forecast attribution.

    Parameters
    ----------
    feature_vector : (n_features,) array for the current date
    current_regime : 'LOW' | 'ELEVATED' | 'CRISIS'
    horizon        : forecast horizon in trading days — 1, 5, or 10
    top_n          : number of drivers to return
    cache          : output of load_explainability_cache()
    le             : fitted LabelEncoder from regime_classifier.pkl

    Returns
    -------
    dict with keys: top_drivers, horizon, current_regime, stability_rho, granger_sig
    """
    if cache is None:
        raise ValueError("cache must be provided — load with load_explainability_cache()")

    feature_cols     = cache["feature_cols"]
    clf_feature_cols = cache["clf_feature_cols"]
    xgb_shap         = cache["xgb_shap_values"]
    feat_means       = cache["feat_means"]
    granger_df       = cache.get("granger_df")
    stability_rho    = None  # Legacy cross-model stability is not Ridge evidence.

    drivers = []

    #  XGBoost SHAP — regime-specific
    cls_list     = list(le.classes_) if le is not None else REGIME_ORDER
    cls_i        = cls_list.index(current_regime) if current_regime in cls_list else 0
    mean_abs_xgb = np.abs(xgb_shap[cls_i]).mean(axis=0)
    top_xgb      = np.argsort(mean_abs_xgb)[::-1][:top_n]

    for fi in top_xgb:
        fname = clf_feature_cols[fi]
        fval  = feature_vector[feature_cols.index(fname)] if fname in feature_cols else 0.0
        fmean = feat_means.get(fname, 0.0)
        drivers.append({
            "feature"   : fname,
            "direction" : infer_direction(fname, fval, fmean),
            "shap_value": round(float(mean_abs_xgb[fi]), 4),
            "source"    : "xgb",
        })

    #  Granger-significant variables
    granger_sig = []
    if granger_df is not None:
        for _, grow in granger_df.iterrows():
            for lag in GRANGER_LAGS:
                p = grow.get(f"lag_{lag}", float("nan"))
                if not np.isnan(p) and p < 0.05:
                    granger_sig.append(grow["variable"])
                    break

    return {
        "top_drivers"    : drivers[:top_n],
        "horizon"        : horizon,
        "current_regime" : current_regime,
        "stability_rho"  : round(float(stability_rho), 4) if stability_rho else None,
        "granger_sig"    : list(set(granger_sig)),
    }

def classifier_snapshot(clf, le, feature_cols, row):
    """Use the fitted estimator's class order and exact training feature order."""
    cols = list(feature_cols)
    if not cols or len(set(cols)) != len(cols):
        raise ValueError("Invalid classifier feature schema")
    names = getattr(clf, "feature_names_in_", None)
    if names is not None and list(names) != cols:
        raise ValueError("Classifier feature order mismatch")
    x = row.loc[cols].to_numpy(dtype=float).reshape(1, -1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite classifier features")
    labels = list(le.inverse_transform(np.asarray(clf.classes_)))
    if len(labels) != 3 or set(labels) != set(REGIME_ORDER):
        raise ValueError("Unexpected classifier classes")
    p = np.asarray(clf.predict_proba(x), dtype=float)
    if p.shape != (1, len(labels)) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid classifier probabilities")
    return x, labels, p[0]


def local_regime_drivers(clf, le, feature_cols, row, top_n=5):
    """Exact XGBoost TreeSHAP in raw margin units, verified against inference."""
    import xgboost as xgb
    x, labels, p = classifier_snapshot(clf, le, feature_cols, row)
    idx = int(np.argmax(p))
    booster = clf.get_booster()
    matrix = xgb.DMatrix(x, feature_names=booster.feature_names)
    best = getattr(clf, "best_iteration", None)
    iteration_range = (0, best + 1) if best is not None else (0, 0)
    contrib = np.asarray(booster.predict(matrix, pred_contribs=True,
                         strict_shape=True, iteration_range=iteration_range))
    margins = np.asarray(booster.predict(matrix, output_margin=True,
                         strict_shape=True, iteration_range=iteration_range))
    if contrib.shape != (1, len(labels), len(feature_cols) + 1) or margins.shape != (1, len(labels)):
        raise ValueError("Unexpected TreeSHAP output shape")
    if not np.isfinite(contrib).all() or not np.allclose(contrib.sum(axis=-1), margins, atol=1e-4, rtol=1e-5):
        raise ValueError("TreeSHAP additivity check failed")
    exp = np.exp(margins[0] - margins[0].max())
    if not np.allclose(exp / exp.sum(), p, atol=1e-5):
        raise ValueError("Explained margins do not match classifier probabilities")
    values = contrib[0, idx, :-1]
    order = np.argsort(-np.abs(values))[:top_n]
    return {
        "top_drivers": [{"feature": feature_cols[i],
                         "direction": "supports" if values[i] > 0 else "opposes" if values[i] < 0 else "neutral",
                         "shap_value": float(values[i]), "source": "xgb"}
                        for i in order],
        "explanation_scope": "local_regime_classifier_margin",
        "explanation_is_local": True,
        "explanation_horizon_trading_days": 5,
        "explanation_status": "available",
        "explained_regime": labels[idx],
        "explanation_units": "raw_class_margin",
        "base_value": float(contrib[0, idx, -1]),
        "model_output": float(margins[0, idx]),
        "all_contributions": {name: float(value) for name, value in zip(feature_cols, values)},
    }
