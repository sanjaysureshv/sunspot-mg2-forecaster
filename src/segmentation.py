"""Solar active-region FITS calibration and segmentation utilities.

Provides helioprojective foreshortening estimation (mu = cos(theta)), exact
plate-scale pixel area conversion in arcsec^2 and km^2, quiet-Sun intensity
normalization, and separate segmentation pipelines for SDO/HMI continuum
images and Aditya-L1 SUIT NB04 (Mg II h) or SDO/AIA 1600 A cutouts.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from astropy.io import fits

ARCSEC_PER_RADIAN = 206264.80624709636
ONE_AU_METERS = 1.495978707e11
SOLAR_RADIUS_METERS = 6.957e8
DEFAULT_SOLAR_RADIUS_ARCSEC = 959.63
DEFAULT_HMI_CDELT_ARCSEC = 0.504043579


def load_fits_image(source: str | Path | bytes | BinaryIO) -> tuple[np.ndarray, fits.Header]:
    """Load a 2D solar image array and FITS header from a path or byte stream.

    Handles both uncompressed PrimaryHDU images and Rice-compressed
    CompImageHDU extensions commonly used by SDO/HMI and SDO/AIA FITS files.
    """
    if isinstance(source, (bytes, bytearray)):
        stream: Any = io.BytesIO(source)
    else:
        stream = source

    with fits.open(stream, memmap=False) as hdul:
        primary_hdr = hdul[0].header if len(hdul) > 0 else None
        structural = {
            "SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND",
            "PCOUNT", "GCOUNT", "XTENSION", "BSCALE", "BZERO", "COMMENT", "HISTORY", "",
        }
        for idx, hdu in enumerate(hdul):
            if hdu.data is None:
                continue
            arr = np.asarray(hdu.data, dtype=np.float64)
            arr = np.squeeze(arr)
            if arr.ndim == 2:
                hdr = hdu.header.copy()
                if idx > 0 and primary_hdr is not None:
                    for key in primary_hdr.keys():
                        if key not in structural and key not in hdr:
                            hdr[key] = primary_hdr[key]
                return arr, hdr

    raise ValueError("No 2D image extension found in the provided FITS file.")


def crop_pixel_box(
    data: np.ndarray,
    header: fits.Header | None,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> tuple[np.ndarray, fits.Header | None]:
    """Crop a 2D image to ``[y0:y1, x0:x1]`` and update WCS ``CRPIX1``/``CRPIX2``."""
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for pixel cropping, got shape {arr.shape}.")

    ny, nx = arr.shape
    y0_c = max(0, min(int(y0), ny))
    y1_c = max(0, min(int(y1), ny))
    x0_c = max(0, min(int(x0), nx))
    x1_c = max(0, min(int(x1), nx))
    if y1_c <= y0_c or x1_c <= x0_c:
        raise ValueError(
            f"Invalid crop box y=[{y0}:{y1}], x=[{x0}:{x1}] for image shape {(ny, nx)}."
        )

    cropped = arr[y0_c:y1_c, x0_c:x1_c].copy()
    if header is None:
        return cropped, None

    new_hdr = header.copy()
    new_hdr["NAXIS1"] = x1_c - x0_c
    new_hdr["NAXIS2"] = y1_c - y0_c
    if "CRPIX1" in new_hdr:
        new_hdr["CRPIX1"] = float(new_hdr["CRPIX1"]) - x0_c
    if "CRPIX2" in new_hdr:
        new_hdr["CRPIX2"] = float(new_hdr["CRPIX2"]) - y0_c
    return cropped, new_hdr


def _unit_to_arcsec_factor(unit: Any) -> float:
    """Convert FITS CUNIT string to an arcsecond multiplier."""
    if unit is None:
        return 1.0
    text = str(unit).strip().lower()
    if text in {"deg", "degree", "degrees"}:
        return 3600.0
    if text in {"rad", "radian", "radians"}:
        return ARCSEC_PER_RADIAN
    if text in {"arcmin", "arcminute", "arcminutes"}:
        return 60.0
    return 1.0


def _get_plate_scale_arcsec(header: fits.Header | dict[str, Any] | None) -> tuple[float, float, bool]:
    """Return absolute (cdelt1_arcsec, cdelt2_arcsec, used_header)."""
    if header is None:
        return DEFAULT_HMI_CDELT_ARCSEC, DEFAULT_HMI_CDELT_ARCSEC, False

    has_cdelt = "CDELT1" in header and "CDELT2" in header
    if not has_cdelt:
        return DEFAULT_HMI_CDELT_ARCSEC, DEFAULT_HMI_CDELT_ARCSEC, False

    f1 = _unit_to_arcsec_factor(header.get("CUNIT1"))
    f2 = _unit_to_arcsec_factor(header.get("CUNIT2"))
    cdelt1 = abs(float(header["CDELT1"])) * f1
    cdelt2 = abs(float(header["CDELT2"])) * f2

    if cdelt1 <= 0 or cdelt2 <= 0:
        return DEFAULT_HMI_CDELT_ARCSEC, DEFAULT_HMI_CDELT_ARCSEC, False
    return cdelt1, cdelt2, True


def _get_observer_distance_m(header: fits.Header | dict[str, Any] | None) -> float:
    """Return observer-Sun distance DSUN_OBS in meters, falling back to 1 AU."""
    if header is None or "DSUN_OBS" not in header:
        return ONE_AU_METERS
    dsun = float(header["DSUN_OBS"])
    if not np.isfinite(dsun) or dsun <= 0:
        return ONE_AU_METERS
    # Guard against headers storing AU instead of meters.
    if dsun < 100.0:
        return dsun * ONE_AU_METERS
    return dsun


def _get_solar_radius_arcsec(header: fits.Header | dict[str, Any] | None, dsun_m: float) -> float:
    """Return apparent solar angular radius in arcsec."""
    if header is not None and "RSUN_OBS" in header:
        rsun_obs = float(header["RSUN_OBS"])
        if np.isfinite(rsun_obs) and rsun_obs > 100.0:
            return rsun_obs
    rsun_ref = SOLAR_RADIUS_METERS
    if header is not None and "RSUN_REF" in header:
        candidate = float(header["RSUN_REF"])
        if np.isfinite(candidate) and candidate > 1e6:
            rsun_ref = candidate
    ratio = min(max(rsun_ref / dsun_m, 0.0), 0.999999)
    return math.asin(ratio) * ARCSEC_PER_RADIAN


def _extract_wcs_params(header: fits.Header | dict[str, Any] | None) -> dict[str, float] | None:
    """Extract helioprojective linear WCS parameters in arcseconds."""
    if header is None:
        return None
    required = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2")
    if not all(k in header for k in required):
        return None

    f1 = _unit_to_arcsec_factor(header.get("CUNIT1"))
    f2 = _unit_to_arcsec_factor(header.get("CUNIT2"))
    cdelt1 = float(header["CDELT1"]) * f1
    cdelt2 = float(header["CDELT2"]) * f2

    if all(k in header for k in ("PC1_1", "PC1_2", "PC2_1", "PC2_2")):
        pc11 = float(header["PC1_1"])
        pc12 = float(header["PC1_2"])
        pc21 = float(header["PC2_1"])
        pc22 = float(header["PC2_2"])
    elif "CROTA2" in header:
        theta_rot = math.radians(float(header["CROTA2"]))
        cos_r = math.cos(theta_rot)
        sin_r = math.sin(theta_rot)
        pc11, pc12 = cos_r, -sin_r
        pc21, pc22 = sin_r, cos_r
    else:
        pc11, pc12, pc21, pc22 = 1.0, 0.0, 0.0, 1.0

    return {
        "crval1": float(header["CRVAL1"]) * f1,
        "crval2": float(header["CRVAL2"]) * f2,
        "crpix1": float(header["CRPIX1"]),
        "crpix2": float(header["CRPIX2"]),
        "m11": cdelt1 * pc11,
        "m12": cdelt1 * pc12,
        "m21": cdelt2 * pc21,
        "m22": cdelt2 * pc22,
        "cdelt1_abs": abs(cdelt1),
        "cdelt2_abs": abs(cdelt2),
    }


def find_sunspot_center_arcsec(
    data: np.ndarray,
    header: fits.Header | dict[str, Any] | None,
    disk_fraction: float = 0.85,
) -> tuple[float, float]:
    """Locate the darkest sunspot core inside ``disk_fraction * R_sun`` in arcsec."""
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}.")

    wcs = _extract_wcs_params(header)
    if wcs is None:
        return 0.0, 0.0

    ny, nx = arr.shape
    dsun_m = _get_observer_distance_m(header)
    rsun_arcsec = _get_solar_radius_arcsec(header, dsun_m)

    yy, xx = np.mgrid[0:ny, 0:nx]
    dx = (xx + 1.0) - wcs["crpix1"]
    dy = (yy + 1.0) - wcs["crpix2"]
    tx = wcs["crval1"] + wcs["m11"] * dx + wcs["m12"] * dy
    ty = wcs["crval2"] + wcs["m21"] * dx + wcs["m22"] * dy

    inside = np.isfinite(arr) & (arr > 0) & ((tx * tx + ty * ty) < (disk_fraction * rsun_arcsec) ** 2)
    if not np.any(inside):
        return 0.0, 0.0

    # Smooth slightly with 3x3 interior box average so isolated hot/dead pixels don't win.
    work = np.where(inside, arr, np.inf)
    if ny >= 3 and nx >= 3:
        interior_valid = inside[1:-1, 1:-1] & inside[:-2, :-2] & inside[2:, 2:] & inside[:-2, 2:] & inside[2:, :-2]
        if np.any(interior_valid):
            box_mean = (
                arr[:-2, :-2] + arr[:-2, 1:-1] + arr[:-2, 2:]
                + arr[1:-1, :-2] + arr[1:-1, 1:-1] + arr[1:-1, 2:]
                + arr[2:, :-2] + arr[2:, 1:-1] + arr[2:, 2:]
            ) / 9.0
            iy, ix = np.unravel_index(int(np.argmin(np.where(interior_valid, box_mean, np.inf))), box_mean.shape)
            return float(tx[iy + 1, ix + 1]), float(ty[iy + 1, ix + 1])

    iy, ix = np.unravel_index(int(np.argmin(work)), work.shape)
    return float(tx[iy, ix]), float(ty[iy, ix])


def crop_around_helioprojective(
    data: np.ndarray,
    header: fits.Header | None,
    tx_arcsec: float,
    ty_arcsec: float,
    fov_arcsec: float = 180.0,
) -> tuple[np.ndarray, fits.Header | None]:
    """Crop a 2D solar image around helioprojective ``(tx_arcsec, ty_arcsec)``."""
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}.")

    wcs = _extract_wcs_params(header)
    if wcs is None:
        raise ValueError("Missing WCS header keywords required for helioprojective cropping.")

    det = wcs["m11"] * wcs["m22"] - wcs["m12"] * wcs["m21"]
    if abs(det) < 1e-12:
        raise ValueError("Singular WCS matrix in FITS header.")

    dtx = tx_arcsec - wcs["crval1"]
    dty = ty_arcsec - wcs["crval2"]
    dx = (wcs["m22"] * dtx - wcs["m12"] * dty) / det
    dy = (-wcs["m21"] * dtx + wcs["m11"] * dty) / det

    cx = int(round(wcs["crpix1"] + dx - 1.0))
    cy = int(round(wcs["crpix2"] + dy - 1.0))

    hw = max(10, int(round((fov_arcsec / 2.0) / max(wcs["cdelt1_abs"], 1e-6))))
    hh = max(10, int(round((fov_arcsec / 2.0) / max(wcs["cdelt2_abs"], 1e-6))))
    return crop_pixel_box(arr, header, cy - hh, cy + hh, cx - hw, cx + hw)


def estimate_mu_details(
    header: fits.Header | dict[str, Any] | None,
    shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Estimate heliocentric mu = cos(theta) and disk coordinates from WCS header.

    Supports helioprojective Cartesian headers (HPLN/HPLT) with optional
    PCi_j or CROTA2 rotation. If WCS keywords are missing, falls back to
    disk center (mu = 1.0) and sets ``mu_estimated=False``.
    """
    if header is None:
        return {
            "mu": 1.0,
            "tx_arcsec": 0.0,
            "ty_arcsec": 0.0,
            "rho": 0.0,
            "rsun_arcsec": DEFAULT_SOLAR_RADIUS_ARCSEC,
            "mu_estimated": False,
        }

    dsun_m = _get_observer_distance_m(header)
    rsun_arcsec = _get_solar_radius_arcsec(header, dsun_m)
    wcs = _extract_wcs_params(header)
    if wcs is None:
        return {
            "mu": 1.0,
            "tx_arcsec": 0.0,
            "ty_arcsec": 0.0,
            "rho": 0.0,
            "rsun_arcsec": rsun_arcsec,
            "mu_estimated": False,
        }

    # FITS CRPIX is 1-based; numpy arrays are 0-based (y, x) -> (NAXIS2, NAXIS1).
    if shape is not None:
        ny, nx = shape
    else:
        nx = int(header.get("NAXIS1", 1))
        ny = int(header.get("NAXIS2", 1))

    dx_pix = (nx + 1) / 2.0 - wcs["crpix1"]
    dy_pix = (ny + 1) / 2.0 - wcs["crpix2"]

    tx = wcs["crval1"] + wcs["m11"] * dx_pix + wcs["m12"] * dy_pix
    ty = wcs["crval2"] + wcs["m21"] * dx_pix + wcs["m22"] * dy_pix

    r_arcsec = math.hypot(tx, ty)
    rho = r_arcsec / rsun_arcsec if rsun_arcsec > 0 else 0.0
    if rho >= 1.0:
        mu = 0.0
    else:
        mu = math.sqrt(max(0.0, 1.0 - rho * rho))

    return {
        "mu": float(mu),
        "tx_arcsec": float(tx),
        "ty_arcsec": float(ty),
        "rho": float(rho),
        "rsun_arcsec": float(rsun_arcsec),
        "mu_estimated": True,
    }


def estimate_mu_from_header(
    header: fits.Header | dict[str, Any] | None,
    shape: tuple[int, int] | None = None,
) -> float:
    """Return heliocentric cosine angle mu = cos(theta) in [0.0, 1.0]."""
    return float(estimate_mu_details(header, shape=shape)["mu"])


def compute_pixel_scales(
    header: fits.Header | dict[str, Any] | None,
    mu: float = 1.0,
    min_mu: float = 0.1,
) -> dict[str, float | bool]:
    """Compute exact pixel area scales in arcsec^2, projected km^2, and mu-corrected km^2."""
    cdelt1_arcsec, cdelt2_arcsec, used_header = _get_plate_scale_arcsec(header)
    dsun_m = _get_observer_distance_m(header)
    km_per_arcsec = dsun_m / (1000.0 * ARCSEC_PER_RADIAN)

    pixel_area_arcsec2 = cdelt1_arcsec * cdelt2_arcsec
    pixel_area_proj_km2 = pixel_area_arcsec2 * (km_per_arcsec ** 2)

    mu_raw = float(mu)
    mu_effective = max(mu_raw, float(min_mu))
    pixel_area_corr_km2 = pixel_area_proj_km2 / mu_effective

    return {
        "cdelt1_arcsec": float(cdelt1_arcsec),
        "cdelt2_arcsec": float(cdelt2_arcsec),
        "dsun_m": float(dsun_m),
        "km_per_arcsec": float(km_per_arcsec),
        "pixel_area_arcsec2": float(pixel_area_arcsec2),
        "pixel_area_proj_km2": float(pixel_area_proj_km2),
        "pixel_area_corr_km2": float(pixel_area_corr_km2),
        "mu_raw": mu_raw,
        "mu_effective": float(mu_effective),
        "plate_scale_from_header": used_header,
    }


def pixel_area_km2(
    header: fits.Header | dict[str, Any] | None,
    mu: float = 1.0,
    min_mu: float = 0.1,
) -> float:
    """Compute the foreshortening-corrected area of one pixel in km^2.

    Uses exact header plate scale (|CDELT1| * |CDELT2| in arcsec^2) and
    DSUN_OBS without halving linear scale, then de-projects by 1 / max(mu, min_mu).
    """
    scales = compute_pixel_scales(header, mu=mu, min_mu=min_mu)
    return float(scales["pixel_area_corr_km2"])


def extract_timestamp(header: fits.Header | dict[str, Any] | None, fallback_index: int = 0) -> str:
    """Extract observation timestamp string from a FITS header."""
    if header is not None:
        for key in ("DATE-OBS", "DATE_OBS", "T_OBS", "T_REC"):
            val = header.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    return f"frame_{fallback_index:03d}"


def detect_chromosphere_instrument(header: fits.Header | dict[str, Any] | None) -> str:
    """Identify chromospheric/UV instrument metadata separately (SUIT vs AIA 1600 A)."""
    if header is None:
        return "UNKNOWN_CHROMOSPHERE"

    instr = str(header.get("INSTRUME", "")).upper()
    telescop = str(header.get("TELESCOP", "")).upper()
    detector = str(header.get("DETECTOR", "")).upper()
    filt = " ".join(
        str(header.get(k, "")).upper()
        for k in ("FILTER", "FILT_NAME", "FTR_NAME", "FILT_ID", "BANDPASS", "FILENAME")
    )
    meta_blob = f"{instr} {telescop} {detector} {filt}"

    wavelnth_val: float | None = None
    for w_key in ("WAVELNTH", "WAVE", "WAVELENGTH"):
        if w_key in header:
            try:
                wavelnth_val = float(header[w_key])
                break
            except (TypeError, ValueError):
                pass

    is_mg2_wave = wavelnth_val is not None and (
        (279.0 <= wavelnth_val <= 281.0) or (2790.0 <= wavelnth_val <= 2810.0)
    )
    is_1600_wave = wavelnth_val is not None and (
        (1595.0 <= wavelnth_val <= 1605.0) or (159.5 <= wavelnth_val <= 160.5)
    )

    if any(tok in meta_blob for tok in ("SUIT", "ADITYA", "NB04", "SUT_")) or is_mg2_wave:
        return "SUIT_MgII_h"
    if "AIA" in meta_blob or "1600" in meta_blob or is_1600_wave:
        return "AIA_1600A"
    return instr or "UNKNOWN_CHROMOSPHERE"


def _extract_exptime_s(header: fits.Header | dict[str, Any] | None) -> float | None:
    """Return positive exposure time in seconds if present in header."""
    if header is None:
        return None
    for key in ("EXPTIME", "XPOSURE", "INT_TIME"):
        if key in header:
            val = float(header[key])
            if np.isfinite(val) and val > 0:
                return val
    return None


def segment_hmi_continuum(
    data: np.ndarray,
    header: fits.Header | dict[str, Any] | None = None,
    umbra_thresh: float = 0.45,
    penumbra_thresh: float = 0.85,
    qs_percentile: float = 85.0,
    use_normalized: bool = True,
    min_mu: float = 0.1,
    min_valid_fraction: float = 0.8,
) -> dict[str, Any]:
    """Segment an SDO/HMI continuum intensity cutout into umbra and penumbra.

    Parameters
    ----------
    data:
        2D HMI continuum cutout array (e.g. DN/s).
    header:
        Optional FITS header with WCS and DSUN_OBS keywords.
    umbra_thresh:
        Upper threshold for umbra (I / I_QS <= umbra_thresh when normalized,
        or raw intensity <= umbra_thresh when ``use_normalized=False``).
    penumbra_thresh:
        Upper threshold for penumbra (umbra_thresh < metric <= penumbra_thresh).
    qs_percentile:
        Percentile of valid pixels used to estimate quiet-Sun intensity I_QS.
    use_normalized:
        If True, divide image by I_QS before thresholding.
    min_mu:
        Minimum floor for mu = cos(theta) when de-projecting pixel areas.
    min_valid_fraction:
        Minimum fraction of finite positive pixels required for ``quality_ok``.
    """
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D HMI continuum array, got shape {arr.shape}.")
    if umbra_thresh >= penumbra_thresh:
        raise ValueError("umbra_thresh must be strictly less than penumbra_thresh.")

    finite_mask = np.isfinite(arr)
    valid_positive = finite_mask & (arr > 0)
    valid_fraction = float(np.count_nonzero(valid_positive) / arr.size) if arr.size else 0.0

    mu_info = estimate_mu_details(header, shape=arr.shape)
    scales = compute_pixel_scales(header, mu=mu_info["mu"], min_mu=min_mu)

    if np.count_nonzero(valid_positive) == 0:
        empty_mask = np.zeros(arr.shape, dtype=bool)
        return {
            "instrument": "SDO_HMI_CONTINUUM",
            "timestamp": extract_timestamp(header),
            "mu": mu_info["mu"],
            "mu_effective": scales["mu_effective"],
            "mu_estimated": mu_info["mu_estimated"],
            "i_qs": 0.0,
            "pixel_area_arcsec2": scales["pixel_area_arcsec2"],
            "pixel_area_proj_km2": scales["pixel_area_proj_km2"],
            "pixel_area_km2": scales["pixel_area_corr_km2"],
            "umbra_pixels": 0,
            "penumbra_pixels": 0,
            "total_pixels": 0,
            "umbra_area_arcsec2": 0.0,
            "penumbra_area_arcsec2": 0.0,
            "total_area_arcsec2": 0.0,
            "umbra_area_km2": 0.0,
            "penumbra_area_km2": 0.0,
            "total_area_km2": 0.0,
            "umbra_mean_norm": np.nan,
            "spot_mean_norm": np.nan,
            "valid_fraction": valid_fraction,
            "quality_ok": False,
            "quality_reason": "No valid positive pixels",
            "umbra_mask": empty_mask,
            "penumbra_mask": empty_mask,
            "total_spot_mask": empty_mask,
            "normalized_image": np.full_like(arr, np.nan),
        }

    i_qs = float(np.nanpercentile(arr[valid_positive], qs_percentile))
    norm_img = np.where(finite_mask, arr / i_qs, np.nan) if i_qs > 0 else np.full_like(arr, np.nan)
    metric = norm_img if use_normalized else arr

    umbra_mask = finite_mask & (metric <= umbra_thresh)
    penumbra_mask = finite_mask & (metric > umbra_thresh) & (metric <= penumbra_thresh)
    total_spot_mask = umbra_mask | penumbra_mask

    u_px = int(np.count_nonzero(umbra_mask))
    p_px = int(np.count_nonzero(penumbra_mask))
    t_px = int(np.count_nonzero(total_spot_mask))

    px_arcsec2 = float(scales["pixel_area_arcsec2"])
    px_corr_km2 = float(scales["pixel_area_corr_km2"])

    quality_ok = valid_fraction >= min_valid_fraction and i_qs > 0
    quality_reason = "OK" if quality_ok else f"Low valid coverage ({valid_fraction:.1%})"

    return {
        "instrument": "SDO_HMI_CONTINUUM",
        "timestamp": extract_timestamp(header),
        "mu": float(mu_info["mu"]),
        "mu_effective": float(scales["mu_effective"]),
        "mu_estimated": bool(mu_info["mu_estimated"]),
        "i_qs": i_qs,
        "pixel_area_arcsec2": px_arcsec2,
        "pixel_area_proj_km2": float(scales["pixel_area_proj_km2"]),
        "pixel_area_km2": px_corr_km2,
        "umbra_pixels": u_px,
        "penumbra_pixels": p_px,
        "total_pixels": t_px,
        "umbra_area_arcsec2": u_px * px_arcsec2,
        "penumbra_area_arcsec2": p_px * px_arcsec2,
        "total_area_arcsec2": t_px * px_arcsec2,
        "umbra_area_km2": u_px * px_corr_km2,
        "penumbra_area_km2": p_px * px_corr_km2,
        "total_area_km2": t_px * px_corr_km2,
        "umbra_mean_norm": float(np.nanmean(norm_img[umbra_mask])) if u_px > 0 else np.nan,
        "spot_mean_norm": float(np.nanmean(norm_img[total_spot_mask])) if t_px > 0 else np.nan,
        "valid_fraction": valid_fraction,
        "quality_ok": bool(quality_ok),
        "quality_reason": quality_reason,
        "umbra_mask": umbra_mask,
        "penumbra_mask": penumbra_mask,
        "total_spot_mask": total_spot_mask,
        "normalized_image": norm_img,
    }


def segment_suit_mg2(
    data: np.ndarray,
    header: fits.Header | dict[str, Any] | None = None,
    instrument: str | None = None,
    umbra_thresh: float = 0.85,
    plage_thresh: float = 1.25,
    qs_percentile: float = 50.0,
    use_normalized: bool = True,
    normalize_exptime: bool = True,
    min_mu: float = 0.1,
    min_valid_fraction: float = 0.8,
) -> dict[str, Any]:
    """Segment chromospheric Mg II h (Aditya-L1 SUIT NB04) or AIA 1600 A cutouts.

    Separates dark umbral cores (``metric <= umbra_thresh``) from bright
    chromospheric plage (``metric >= plage_thresh``), ensuring bright plage is
    never inverted as dark pixels. Tracks exposure normalization, quiet-Sun
    excess emission, and coverage quality flags.
    """
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D chromospheric array, got shape {arr.shape}.")
    if umbra_thresh >= plage_thresh:
        raise ValueError("umbra_thresh must be strictly less than plage_thresh.")

    detected_instrument = instrument or detect_chromosphere_instrument(header)
    exptime_s = _extract_exptime_s(header)
    work_arr = arr / exptime_s if (normalize_exptime and exptime_s is not None) else arr.copy()

    finite_mask = np.isfinite(work_arr)
    valid_positive = finite_mask & (work_arr > 0)
    valid_fraction = float(np.count_nonzero(valid_positive) / work_arr.size) if work_arr.size else 0.0

    mu_info = estimate_mu_details(header, shape=work_arr.shape)
    scales = compute_pixel_scales(header, mu=mu_info["mu"], min_mu=min_mu)

    if np.count_nonzero(valid_positive) == 0:
        empty_mask = np.zeros(work_arr.shape, dtype=bool)
        return {
            "instrument": detected_instrument,
            "timestamp": extract_timestamp(header),
            "exptime_s": exptime_s,
            "mu": float(mu_info["mu"]),
            "mu_effective": float(scales["mu_effective"]),
            "mu_estimated": bool(mu_info["mu_estimated"]),
            "i_qs": 0.0,
            "pixel_area_arcsec2": float(scales["pixel_area_arcsec2"]),
            "pixel_area_km2": float(scales["pixel_area_corr_km2"]),
            "umbra_pixels": 0,
            "plage_pixels": 0,
            "umbra_area_arcsec2": 0.0,
            "plage_area_arcsec2": 0.0,
            "umbra_area_km2": 0.0,
            "plage_area_km2": 0.0,
            "umbra_mean_intensity": np.nan,
            "umbra_total_intensity": 0.0,
            "plage_mean_intensity": np.nan,
            "plage_total_intensity": 0.0,
            "plage_excess_intensity": 0.0,
            "excess_emission_norm": 0.0,
            "valid_fraction": valid_fraction,
            "quality_ok": False,
            "quality_reason": "No valid positive pixels",
            "umbra_mask": empty_mask,
            "plage_mask": empty_mask,
            "normalized_image": np.full_like(work_arr, np.nan),
        }

    i_qs = float(np.nanpercentile(work_arr[valid_positive], qs_percentile))
    norm_img = np.where(finite_mask, work_arr / i_qs, np.nan) if i_qs > 0 else np.full_like(work_arr, np.nan)
    metric = norm_img if use_normalized else work_arr

    # Explicit mask directions: dark umbra <= umbra_thresh, bright plage >= plage_thresh.
    umbra_mask = finite_mask & (metric <= umbra_thresh)
    plage_mask = finite_mask & (metric >= plage_thresh)

    u_px = int(np.count_nonzero(umbra_mask))
    pl_px = int(np.count_nonzero(plage_mask))

    px_arcsec2 = float(scales["pixel_area_arcsec2"])
    px_corr_km2 = float(scales["pixel_area_corr_km2"])

    u_vals = work_arr[umbra_mask]
    pl_vals = work_arr[plage_mask]

    u_mean = float(np.mean(u_vals)) if u_px > 0 else np.nan
    u_total = float(np.sum(u_vals)) if u_px > 0 else 0.0
    pl_mean = float(np.mean(pl_vals)) if pl_px > 0 else np.nan
    pl_total = float(np.sum(pl_vals)) if pl_px > 0 else 0.0
    pl_excess_intensity = float(np.sum(pl_vals - i_qs)) if pl_px > 0 else 0.0
    excess_emission_norm = float(np.sum(norm_img[plage_mask] - 1.0)) if pl_px > 0 else 0.0

    issues: list[str] = []
    if valid_fraction < min_valid_fraction:
        issues.append(f"Low valid pixel coverage ({valid_fraction:.1%})")
    if i_qs <= 0:
        issues.append("Non-positive quiet-Sun baseline")
    if pl_px == 0:
        issues.append("Zero plage pixels detected")

    quality_ok = len(issues) == 0
    quality_reason = "OK" if quality_ok else "; ".join(issues)

    return {
        "instrument": detected_instrument,
        "timestamp": extract_timestamp(header),
        "exptime_s": exptime_s,
        "mu": float(mu_info["mu"]),
        "mu_effective": float(scales["mu_effective"]),
        "mu_estimated": bool(mu_info["mu_estimated"]),
        "i_qs": i_qs,
        "pixel_area_arcsec2": px_arcsec2,
        "pixel_area_km2": px_corr_km2,
        "umbra_pixels": u_px,
        "plage_pixels": pl_px,
        "umbra_area_arcsec2": u_px * px_arcsec2,
        "plage_area_arcsec2": pl_px * px_arcsec2,
        "umbra_area_km2": u_px * px_corr_km2,
        "plage_area_km2": pl_px * px_corr_km2,
        "umbra_mean_intensity": u_mean,
        "umbra_total_intensity": u_total,
        "plage_mean_intensity": pl_mean,
        "plage_total_intensity": pl_total,
        "plage_excess_intensity": pl_excess_intensity,
        "excess_emission_norm": excess_emission_norm,
        "valid_fraction": valid_fraction,
        "quality_ok": bool(quality_ok),
        "quality_reason": quality_reason,
        "umbra_mask": umbra_mask,
        "plage_mask": plage_mask,
        "normalized_image": norm_img,
    }
