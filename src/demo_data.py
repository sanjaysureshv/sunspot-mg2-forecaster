"""Built-in lightweight synthetic active-region FITS cutout sequence for demo mode.

Generates paired 2D SDO/HMI continuum and Aditya-L1 SUIT NB04 (Mg II h)
arrays with physically consistent FITS WCS headers so the Streamlit app works
out of the box without network downloads or large FITS binaries in Git.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from astropy.io import fits


def _make_wcs_header(
    *,
    timestamp: str,
    nx: int,
    ny: int,
    tx_arcsec: float,
    ty_arcsec: float,
    cdelt_arcsec: float,
    instrument: str,
    telescop: str,
    wavelnth: str,
    exptime: float,
    dsun_obs: float = 1.5209389721297412e11,
    rsun_obs: float = 944.0,
) -> fits.Header:
    """Create a minimal helioprojective FITS header for a cutout."""
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -64
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx
    hdr["NAXIS2"] = ny
    hdr["DATE-OBS"] = timestamp
    hdr["TELESCOP"] = telescop
    hdr["INSTRUME"] = instrument
    hdr["WAVELNTH"] = wavelnth
    hdr["EXPTIME"] = exptime
    hdr["CTYPE1"] = "HPLN-TAN"
    hdr["CTYPE2"] = "HPLT-TAN"
    hdr["CUNIT1"] = "arcsec"
    hdr["CUNIT2"] = "arcsec"
    hdr["CRPIX1"] = (nx + 1) / 2.0
    hdr["CRPIX2"] = (ny + 1) / 2.0
    hdr["CRVAL1"] = round(tx_arcsec, 3)
    hdr["CRVAL2"] = round(ty_arcsec, 3)
    hdr["CDELT1"] = cdelt_arcsec
    hdr["CDELT2"] = cdelt_arcsec
    hdr["DSUN_OBS"] = dsun_obs
    hdr["RSUN_OBS"] = rsun_obs
    hdr["BUNIT"] = "DN/s" if "HMI" in instrument else "DN"
    return hdr


def generate_demo_sequence(
    n_steps: int = 16,
    cadence_hours: float = 12.0,
    seed: int = 42,
    include_coverage_dropout: bool = True,
) -> list[dict[str, Any]]:
    """Build a synthetic paired HMI + SUIT NB04 cutout sequence over ~7.5 days.

    Models an active region growing to peak area/emission around days 3–5
    followed by gradual decay, rotating across the solar disk (varying mu),
    plus one optional partial-coverage frame to demonstrate quality filtering.
    """
    rng = np.random.default_rng(seed)
    start_dt = datetime(2025, 7, 29, 0, 0, 0, tzinfo=timezone.utc)

    hmi_ny, hmi_nx = 64, 64
    suit_ny, suit_nx = 96, 96

    yy_h, xx_h = np.mgrid[0:hmi_ny, 0:hmi_nx]
    yy_s, xx_s = np.mgrid[0:suit_ny, 0:suit_nx]

    sequence: list[dict[str, Any]] = []
    for i in range(n_steps):
        t_hours = i * cadence_hours
        t_days = t_hours / 24.0
        obs_dt = start_dt + timedelta(hours=t_hours)
        ts_str = obs_dt.strftime("%Y-%m-%dT%H:%M:%S")

        # Smooth growth-peak-decay envelope matching multi-day AR evolution.
        growth = np.exp(-0.5 * ((t_days - 3.6) / 2.2) ** 2)
        secondary = 0.22 * np.exp(-0.5 * ((t_days - 4.8) / 1.0) ** 2)
        activity_scale = 0.55 + 0.65 * (growth + secondary)

        # East-to-west solar disk rotation in helioprojective longitude (arcsec).
        tx_arcsec = -480.0 + (960.0 * i / max(1, n_steps - 1))
        ty_arcsec = 190.0 - 15.0 * np.sin(0.4 * i)

        # --- SDO/HMI Continuum (~44,500 DN/s quiet Sun; dark core ~8,000-18,000) ---
        cx_h = hmi_nx / 2.0 + 1.5 * np.sin(0.35 * i)
        cy_h = hmi_ny / 2.0 + 1.0 * np.cos(0.30 * i)
        r2_h = ((xx_h - cx_h) / (1.05 * activity_scale)) ** 2 + ((yy_h - cy_h) / (0.95 * activity_scale)) ** 2

        # Secondary pore matching notebook observation.
        r2_pore = ((xx_h - (cx_h + 10.0)) / 0.7) ** 2 + ((yy_h - (cy_h - 6.0)) / 0.7) ** 2

        qs_hmi = 44500.0 + rng.normal(0.0, 420.0, size=(hmi_ny, hmi_nx))
        penumbra_dip = 16500.0 * np.exp(-r2_h / 95.0)
        umbra_dip = 20500.0 * np.exp(-r2_h / 24.0) + 17000.0 * np.exp(-r2_pore / 12.0)
        hmi_data = np.clip(qs_hmi - penumbra_dip - umbra_dip, 4500.0, 49500.0)

        hmi_hdr = _make_wcs_header(
            timestamp=ts_str,
            nx=hmi_nx,
            ny=hmi_ny,
            tx_arcsec=tx_arcsec,
            ty_arcsec=ty_arcsec,
            cdelt_arcsec=0.504043579,
            instrument="HMI_SIDE1",
            telescop="SDO/HMI",
            wavelnth="6173",
            exptime=1.0,
        )

        # --- Aditya-L1 SUIT NB04 (~7,200 DN/s quiet Sun; dark core <=6,500; bright plage >=9,000) ---
        exptime_s = 1.4
        cx_s = suit_nx / 2.0 + 2.0 * np.sin(0.35 * i)
        cy_s = suit_ny / 2.0 + 1.5 * np.cos(0.30 * i)
        dx_s = xx_s - cx_s
        dy_s = yy_s - cy_s
        r2_s = (dx_s / (1.1 * activity_scale)) ** 2 + (dy_s / (0.95 * activity_scale)) ** 2

        # Bright plage lobes flanking the sunspot umbra.
        r2_plage_e = ((dx_s - 12.0) / (1.3 * activity_scale)) ** 2 + ((dy_s - 3.0) / (1.1 * activity_scale)) ** 2
        r2_plage_w = ((dx_s + 13.0) / (1.2 * activity_scale)) ** 2 + ((dy_s + 5.0) / (1.2 * activity_scale)) ** 2

        qs_suit_rate = 7200.0 + rng.normal(0.0, 140.0, size=(suit_ny, suit_nx))
        plage_boost = (
            5800.0 * activity_scale * np.exp(-r2_plage_e / 150.0)
            + 4600.0 * activity_scale * np.exp(-r2_plage_w / 180.0)
        )
        umbra_core_dip = 3200.0 * np.exp(-r2_s / 38.0)
        suit_rate = np.clip(qs_suit_rate + plage_boost - umbra_core_dip, 3200.0, 18500.0)

        # Simulate one partial-coverage SUIT frame around day 4 (like the 2 Aug dip).
        if include_coverage_dropout and i == n_steps // 2:
            suit_rate[:, : int(suit_nx * 0.52)] = 0.0

        suit_counts = suit_rate * exptime_s
        suit_hdr = _make_wcs_header(
            timestamp=ts_str,
            nx=suit_nx,
            ny=suit_ny,
            tx_arcsec=tx_arcsec,
            ty_arcsec=ty_arcsec,
            cdelt_arcsec=0.70,
            instrument="SUIT",
            telescop="Aditya-L1",
            wavelnth="280.3",
            exptime=exptime_s,
        )
        suit_hdr["FILTER"] = "NB04"

        sequence.append(
            {
                "timestamp": ts_str,
                "hmi_data": hmi_data,
                "hmi_header": hmi_hdr,
                "suit_data": suit_counts,
                "suit_header": suit_hdr,
            }
        )

    return sequence
