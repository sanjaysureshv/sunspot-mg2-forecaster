"""Core package for sunspot morphodynamics and Mg II h / UV forecasting."""

from src.features import (
    add_rate_features,
    build_lag_dataset,
    run_forecast_experiment,
)
from src.segmentation import (
    estimate_mu_from_header,
    pixel_area_km2,
    segment_hmi_continuum,
    segment_suit_mg2,
)

__all__ = [
    "estimate_mu_from_header",
    "pixel_area_km2",
    "segment_hmi_continuum",
    "segment_suit_mg2",
    "add_rate_features",
    "build_lag_dataset",
    "run_forecast_experiment",
]
