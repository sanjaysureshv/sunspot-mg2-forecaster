"""Temporal rate-of-change feature engineering and Ridge forecasting vs. persistence."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_RATE_MAP: dict[str, str] = {
    "umbra_area_km2": "dA_u_dt",
    "total_area_km2": "dA_total_dt",
    "excess_emission_norm": "dE_mg2_dt",
}


def flag_coverage_anomalies(
    df: pd.DataFrame,
    check_cols: Sequence[str] = ("plage_total_intensity", "excess_emission_norm"),
    quality_col: str = "quality_ok",
    reason_col: str = "quality_reason",
    drop_ratio: float = 0.15,
) -> pd.DataFrame:
    """Flag abrupt single-frame dropouts (e.g. partial disk coverage) in-place on a copy.

    A frame is flagged only if its value falls below ``drop_ratio`` times the
    surrounding neighbor median, preventing missing-coverage dips from creating
    artificial rate spikes.
    """
    out = df.copy()
    if quality_col not in out.columns:
        out[quality_col] = True
    if reason_col not in out.columns:
        out[reason_col] = "OK"

    out[quality_col] = out[quality_col].fillna(True).astype(bool)
    out[reason_col] = out[reason_col].fillna("OK").astype(str)

    if len(out) < 3:
        return out

    for col in check_cols:
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        for i in range(1, len(vals) - 1):
            if not out.iloc[i][quality_col]:
                continue
            left, mid, right = vals[i - 1], vals[i], vals[i + 1]
            if not (np.isfinite(left) and np.isfinite(mid) and np.isfinite(right)):
                continue
            neighbor_ref = min(left, right)
            if neighbor_ref > 0 and mid < drop_ratio * neighbor_ref:
                out.loc[out.index[i], quality_col] = False
                prev_reason = out.loc[out.index[i], reason_col]
                note = f"Sudden {col} dropout (<{drop_ratio:.0%} of neighbors)"
                out.loc[out.index[i], reason_col] = note if prev_reason == "OK" else f"{prev_reason}; {note}"

    return out


def _parse_timestamps_hours(series: pd.Series) -> pd.Series:
    """Convert timestamp column to elapsed hours as float64."""
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if parsed.notna().all():
        t0 = parsed.iloc[0]
        return (parsed - t0).dt.total_seconds() / 3600.0

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric - numeric.iloc[0]

    raise ValueError("Unable to parse timestamp column into datetimes or numeric hours.")


def add_rate_features(
    df: pd.DataFrame,
    time_col: str = "timestamp",
    rate_map: dict[str, str] | None = None,
    quality_col: str = "quality_ok",
    detect_dropouts: bool = True,
) -> pd.DataFrame:
    """Sort chronologically and compute clean temporal derivatives (per hour).

    Only consecutive frames marked ``quality_ok == True`` are differenced so
    corrupted or partial-coverage frames do not inject false derivative spikes.
    """
    if df.empty:
        return df.copy()
    if time_col not in df.columns:
        raise KeyError(f"Missing time column '{time_col}' in DataFrame.")

    work = df.copy()
    parsed_dt = pd.to_datetime(work[time_col], utc=True, errors="coerce")
    if parsed_dt.notna().all():
        work["_sort_key"] = parsed_dt
    else:
        work["_sort_key"] = np.arange(len(work))
    work = work.sort_values("_sort_key", kind="mergesort").drop(columns=["_sort_key"]).reset_index(drop=True)

    if detect_dropouts:
        work = flag_coverage_anomalies(work, quality_col=quality_col)
    elif quality_col not in work.columns:
        work[quality_col] = True

    elapsed_hours = _parse_timestamps_hours(work[time_col])
    work["elapsed_hours"] = elapsed_hours

    mapping = dict(DEFAULT_RATE_MAP if rate_map is None else rate_map)
    if "dE_mg2_dt" not in mapping.values() and "excess_emission_norm" not in work.columns:
        if "plage_total_intensity" in work.columns:
            mapping["plage_total_intensity"] = "dE_mg2_dt"

    # Compute finite differences strictly across valid frames.
    valid_idx = work.index[work[quality_col].astype(bool)]
    for rate_col in mapping.values():
        work[rate_col] = np.nan

    if len(valid_idx) >= 2:
        dt_valid = work.loc[valid_idx, "elapsed_hours"].diff()
        dt_valid = dt_valid.where(dt_valid > 0)

        for src_col, rate_col in mapping.items():
            if src_col not in work.columns:
                continue
            vals = pd.to_numeric(work.loc[valid_idx, src_col], errors="coerce")
            work.loc[valid_idx, rate_col] = vals.diff() / dt_valid

    return work


def build_lag_dataset(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str] | None = None,
    n_lags: int = 2,
    horizon: int = 1,
    time_col: str = "timestamp",
    quality_col: str = "quality_ok",
) -> dict[str, Any]:
    """Construct a leak-free lagged feature matrix and persistence baseline.

    Returns a dictionary containing ``X``, ``y``, ``baseline``, ``timestamps``,
    ``target_timestamps``, ``feature_names``, and ``latest_X`` for next-step
    forecasting.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    work = df.copy()
    if quality_col in work.columns:
        work = work[work[quality_col].astype(bool)].reset_index(drop=True)

    if feature_cols is None:
        candidate_cols = [
            target_col,
            "umbra_area_km2",
            "total_area_km2",
            "excess_emission_norm",
            "dA_u_dt",
            "dA_total_dt",
            "dE_mg2_dt",
        ]
        selected_cols = []
        for c in candidate_cols:
            if c in work.columns and c not in selected_cols:
                selected_cols.append(c)
    else:
        selected_cols = list(dict.fromkeys([target_col, *feature_cols]))
        missing = [c for c in selected_cols if c not in work.columns]
        if missing:
            raise KeyError(f"Missing requested feature columns: {missing}")

    lag_frames: dict[str, pd.Series] = {}
    for col in selected_cols:
        series = pd.to_numeric(work[col], errors="coerce")
        for lag in range(n_lags):
            lag_frames[f"{col}_lag{lag}"] = series.shift(lag)

    lag_df = pd.DataFrame(lag_frames, index=work.index)
    feature_names = list(lag_df.columns)

    target_series = pd.to_numeric(work[target_col], errors="coerce")
    y_future = target_series.shift(-horizon)
    baseline_series = target_series  # Persistence baseline: y_hat(t + h) = y(t)
    target_ts = work[time_col].shift(-horizon) if time_col in work.columns else pd.Series(work.index).shift(-horizon)
    origin_ts = work[time_col] if time_col in work.columns else pd.Series(work.index)

    valid_supervised = lag_df.notna().all(axis=1) & y_future.notna() & baseline_series.notna()
    X = lag_df.loc[valid_supervised].reset_index(drop=True)
    y = y_future.loc[valid_supervised].to_numpy(dtype=np.float64)
    baseline = baseline_series.loc[valid_supervised].to_numpy(dtype=np.float64)
    origin_timestamps = origin_ts.loc[valid_supervised].reset_index(drop=True)
    target_timestamps = target_ts.loc[valid_supervised].reset_index(drop=True)

    valid_latest = lag_df.notna().all(axis=1) & baseline_series.notna()
    if valid_latest.any():
        last_idx = valid_latest[valid_latest].index[-1]
        latest_X = lag_df.loc[[last_idx]].reset_index(drop=True)
        latest_timestamp = origin_ts.loc[last_idx]
        latest_value = float(baseline_series.loc[last_idx])
    else:
        latest_X = pd.DataFrame(columns=feature_names)
        latest_timestamp = None
        latest_value = float("nan")

    return {
        "X": X,
        "y": y,
        "baseline": baseline,
        "timestamps": origin_timestamps,
        "target_timestamps": target_timestamps,
        "feature_names": feature_names,
        "latest_X": latest_X,
        "latest_timestamp": latest_timestamp,
        "latest_value": latest_value,
        "n_clean_frames": len(work),
    }


def run_forecast_experiment(
    df: pd.DataFrame,
    target_col: str = "excess_emission_norm",
    feature_cols: Sequence[str] | None = None,
    n_lags: int = 2,
    horizon: int = 1,
    test_fraction: float = 0.3,
    alpha: float = 1.0,
    time_col: str = "timestamp",
    quality_col: str = "quality_ok",
) -> dict[str, Any]:
    """Train StandardScaler + Ridge regression and compare against persistence.

    Uses a strict time-ordered train/validation split (no shuffling) and also
    fits on all clean lag samples to produce an upcoming horizon forecast.
    """
    dataset = build_lag_dataset(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        n_lags=n_lags,
        horizon=horizon,
        time_col=time_col,
        quality_col=quality_col,
    )

    X: pd.DataFrame = dataset["X"]
    y: np.ndarray = dataset["y"]
    baseline: np.ndarray = dataset["baseline"]
    n_samples = len(X)

    if n_samples < 3:
        raise ValueError(
            f"Only {n_samples} supervised sample(s) available after lagging "
            f"(clean frames={dataset['n_clean_frames']}, n_lags={n_lags}, horizon={horizon}). "
            "Reduce n_lags/horizon or add more valid observations."
        )

    n_test = max(1, int(round(n_samples * test_fraction)))
    n_test = min(n_test, n_samples - 2)
    n_train = n_samples - n_test

    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    base_test = baseline[n_train:]

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred_test = pipeline.predict(X_test)

    model_mae = float(mean_absolute_error(y_test, y_pred_test))
    model_rmse = float(root_mean_squared_error(y_test, y_pred_test))
    baseline_mae = float(mean_absolute_error(y_test, base_test))
    baseline_rmse = float(root_mean_squared_error(y_test, base_test))

    mae_skill = float(1.0 - model_mae / baseline_mae) if baseline_mae > 0 else float("nan")
    rmse_skill = float(1.0 - model_rmse / baseline_rmse) if baseline_rmse > 0 else float("nan")

    # Refit on all supervised samples for the upcoming forecast point.
    full_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )
    full_pipeline.fit(X, y)
    next_pred = (
        float(full_pipeline.predict(dataset["latest_X"])[0])
        if not dataset["latest_X"].empty
        else float("nan")
    )

    ridge_model: Ridge = full_pipeline.named_steps["ridge"]
    coef_df = pd.DataFrame(
        {
            "feature": dataset["feature_names"],
            "standardized_coef": ridge_model.coef_,
            "abs_coef": np.abs(ridge_model.coef_),
        }
    ).sort_values("abs_coef", ascending=False, kind="mergesort").reset_index(drop=True)

    eval_df = pd.DataFrame(
        {
            "origin_timestamp": dataset["timestamps"].iloc[n_train:].values,
            "target_timestamp": dataset["target_timestamps"].iloc[n_train:].values,
            "actual": y_test,
            "ridge_pred": y_pred_test,
            "persistence_pred": base_test,
        }
    )

    return {
        "target_col": target_col,
        "n_samples": n_samples,
        "n_train": n_train,
        "n_test": n_test,
        "n_lags": n_lags,
        "horizon": horizon,
        "alpha": float(alpha),
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "mae_skill": mae_skill,
        "rmse_skill": rmse_skill,
        "next_forecast": next_pred,
        "persistence_next": dataset["latest_value"],
        "latest_timestamp": dataset["latest_timestamp"],
        "eval_df": eval_df,
        "coefficients": coef_df,
        "feature_names": dataset["feature_names"],
    }
