"""Offline FITS download and cutout helper using SunPy Fido (HMI + AIA 1600 A).

Run this script locally (never inside the Streamlit web app) to download
SDO/HMI continuum and SDO/AIA 1600 A FITS files when ISRO PRADAN is unavailable,
crop them cleanly with Cutout2D (fixing the 2D `cutout.data` indexing bug),
and export lightweight cutouts + a ready-to-upload CSV time series.

Example:
    python scripts/download_and_crop.py --start 2025-07-31T00:00 --end 2025-08-05T00:00 \
        --cadence-hours 12 --tx -120 --ty 180 --fov-arcsec 180
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
import numpy as np
import pandas as pd

# Allow running directly as `python scripts/download_and_crop.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import add_rate_features
from src.segmentation import load_fits_image, segment_hmi_continuum, segment_suit_mg2


def crop_fits_to_cutout(
    fits_path: Path,
    out_path: Path,
    tx_arcsec: float,
    ty_arcsec: float,
    fov_arcsec: float,
) -> Path:
    """Crop a full-disk solar FITS file around (tx_arcsec, ty_arcsec) and preserve metadata."""
    try:
        import sunpy.coordinates  # noqa: F401  # Registers helioprojective SkyCoord frame.
    except ImportError as exc:
        raise RuntimeError(
            "sunpy is required for WCS SkyCoord cropping. Install with: pip install -r requirements-offline.txt"
        ) from exc

    data, header = load_fits_image(fits_path)
    wcs = WCS(header, naxis=2)
    obstime = header.get("DATE-OBS") or header.get("T_OBS")
    center = SkyCoord(
        tx_arcsec * u.arcsec,
        ty_arcsec * u.arcsec,
        frame="helioprojective",
        observer="earth",
        obstime=obstime,
    )
    size = u.Quantity([fov_arcsec, fov_arcsec], u.arcsec)

    cutout = Cutout2D(data, position=center, size=size, wcs=wcs, mode="trim")

    # Note: cutout.data is already a 2D array (do NOT index cutout.data[0]).
    out_header = header.copy()
    out_header.update(cutout.wcs.to_header())
    out_hdu = fits.PrimaryHDU(data=cutout.data, header=out_header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_hdu.writeto(out_path, overwrite=True)
    return out_path


def fetch_hmi_and_aia1600(
    start: str,
    end: str,
    cadence_hours: float,
    raw_dir: Path,
) -> tuple[list[Path], list[Path]]:
    """Download paired SDO/HMI continuum and SDO/AIA 1600 A FITS via SunPy Fido."""
    try:
        from sunpy.net import Fido, attrs as a
    except ImportError as exc:
        raise RuntimeError(
            "sunpy is required for offline downloads. Install with: pip install -r requirements-offline.txt"
        ) from exc

    cadence = cadence_hours * u.hour
    hmi_query = Fido.search(
        a.Time(start, end),
        a.Instrument.hmi,
        a.Physobs.intensity,
        a.Sample(cadence),
    )
    aia_query = Fido.search(
        a.Time(start, end),
        a.Instrument.aia,
        a.Wavelength(1600 * u.AA),
        a.Sample(cadence),
    )

    hmi_dir = raw_dir / "hmi"
    aia_dir = raw_dir / "aia_1600"
    hmi_dir.mkdir(parents=True, exist_ok=True)
    aia_dir.mkdir(parents=True, exist_ok=True)

    hmi_files = [Path(p) for p in Fido.fetch(hmi_query, path=str(hmi_dir / "{file}"))]
    aia_files = [Path(p) for p in Fido.fetch(aia_query, path=str(aia_dir / "{file}"))]
    return sorted(hmi_files), sorted(aia_files)


def process_cutout_pairs_to_csv(
    hmi_cutouts: list[Path],
    uv_cutouts: list[Path],
    csv_out: Path,
) -> Path:
    """Run segmentation + rate feature extraction on paired cutouts and export CSV."""
    rows = []
    for hmi_path, uv_path in zip(sorted(hmi_cutouts), sorted(uv_cutouts)):
        with fits.open(hmi_path) as h1:
            hmi_res = segment_hmi_continuum(h1[0].data, h1[0].header)
        with fits.open(uv_path) as h2:
            uv_res = segment_suit_mg2(h2[0].data, h2[0].header)

        rows.append(
            {
                "timestamp": hmi_res["timestamp"],
                "hmi_instrument": hmi_res["instrument"],
                "chromosphere_instrument": uv_res["instrument"],
                "mu": hmi_res["mu"],
                "umbra_area_arcsec2": hmi_res["umbra_area_arcsec2"],
                "penumbra_area_arcsec2": hmi_res["penumbra_area_arcsec2"],
                "total_area_arcsec2": hmi_res["total_area_arcsec2"],
                "umbra_area_km2": hmi_res["umbra_area_km2"],
                "penumbra_area_km2": hmi_res["penumbra_area_km2"],
                "total_area_km2": hmi_res["total_area_km2"],
                "chromo_umbra_mean_intensity": uv_res["umbra_mean_intensity"],
                "chromo_umbra_total_intensity": uv_res["umbra_total_intensity"],
                "plage_area_km2": uv_res["plage_area_km2"],
                "plage_mean_intensity": uv_res["plage_mean_intensity"],
                "plage_total_intensity": uv_res["plage_total_intensity"],
                "excess_emission_norm": uv_res["excess_emission_norm"],
                "quality_ok": bool(hmi_res["quality_ok"] and uv_res["quality_ok"]),
                "quality_reason": uv_res["quality_reason"] if not uv_res["quality_ok"] else hmi_res["quality_reason"],
            }
        )

    df = add_rate_features(pd.DataFrame(rows))
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)
    return csv_out


def find_darkest_sunspot_arcsec(fits_path: Path) -> tuple[float, float]:
    """Locate the darkest sunspot core inside 0.85 solar radii in helioprojective arcsec."""
    import sunpy.coordinates  # noqa: F401

    data, header = load_fits_image(fits_path)
    wcs = WCS(header, naxis=2)
    ny, nx = data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]

    coords = wcs.pixel_to_world(xx, yy)
    tx_grid = coords.Tx.to_value(u.arcsec)
    ty_grid = coords.Ty.to_value(u.arcsec)
    rsun = float(header.get("RSUN_OBS", 959.63))
    inside_disk = np.isfinite(data) & (data > 0) & ((tx_grid ** 2 + ty_grid ** 2) < (0.85 * rsun) ** 2)

    if not np.any(inside_disk):
        return 0.0, 0.0

    masked = np.where(inside_disk, data, np.inf)
    iy, ix = np.unravel_index(int(np.argmin(masked)), masked.shape)
    return float(tx_grid[iy, ix]), float(ty_grid[iy, ix])


def main() -> None:
    default_end = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT00:00")
    default_start = (datetime.now(timezone.utc) - timedelta(days=4)).strftime("%Y-%m-%dT00:00")

    parser = argparse.ArgumentParser(description="Offline SDO/HMI + AIA 1600 A downloader and cutout builder.")
    parser.add_argument("--start", default=default_start, help="Start UTC time (default: 4 days ago)")
    parser.add_argument("--end", default=default_end, help="End UTC time (default: yesterday)")
    parser.add_argument("--cadence-hours", type=float, default=12.0, help="Sampling cadence in hours")
    parser.add_argument("--tx", type=float, default=None, help="Target helioprojective X (arcsec); auto if omitted")
    parser.add_argument("--ty", type=float, default=None, help="Target helioprojective Y (arcsec); auto if omitted")
    parser.add_argument("--fov-arcsec", type=float, default=240.0, help="Square cutout field of view in arcsec")
    parser.add_argument("--out-dir", type=Path, default=Path("data/cutouts"), help="Directory for lightweight cutouts")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory for full-disk FITS (gitignored)")
    args = parser.parse_args()

    hmi_raw, aia_raw = fetch_hmi_and_aia1600(args.start, args.end, args.cadence_hours, args.raw_dir)
    if not hmi_raw or not aia_raw:
        raise RuntimeError("No matching HMI or AIA 1600 A files were returned for that time window.")

    hmi_cuts = []
    aia_cuts = []
    for h_path, a_path in zip(hmi_raw, aia_raw):
        if args.tx is None or args.ty is None:
            tx, ty = find_darkest_sunspot_arcsec(h_path)
        else:
            tx, ty = args.tx, args.ty
        hmi_cuts.append(crop_fits_to_cutout(h_path, args.out_dir / "hmi" / h_path.name, tx, ty, args.fov_arcsec))
        aia_cuts.append(crop_fits_to_cutout(a_path, args.out_dir / "aia_1600" / a_path.name, tx, ty, args.fov_arcsec))

    csv_path = process_cutout_pairs_to_csv(hmi_cuts, aia_cuts, args.out_dir / "active_region_timeseries.csv")
    print(f"Saved {len(hmi_cuts)} HMI cutouts, {len(aia_cuts)} AIA 1600 A cutouts, and CSV: {csv_path}")


if __name__ == "__main__":
    main()
