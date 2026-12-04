"""Unit tests for FITS calibration, segmentation, rate features, and forecasting."""

from __future__ import annotations

import io
import math
import unittest

import numpy as np
import pandas as pd
from astropy.io import fits

from src.demo_data import generate_demo_sequence
from src.features import add_rate_features, run_forecast_experiment
from src.segmentation import (
    crop_around_helioprojective,
    crop_pixel_box,
    estimate_mu_from_header,
    find_sunspot_center_arcsec,
    load_fits_image,
    pixel_area_km2,
    segment_hmi_continuum,
    segment_suit_mg2,
)


class TestCalibrationAndSegmentation(unittest.TestCase):
    def _hmi_header(self, tx: float = 0.0, ty: float = 0.0) -> fits.Header:
        hdr = fits.Header()
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = 60
        hdr["NAXIS2"] = 61
        hdr["CTYPE1"] = "HPLN-TAN"
        hdr["CTYPE2"] = "HPLT-TAN"
        hdr["CUNIT1"] = "arcsec"
        hdr["CUNIT2"] = "arcsec"
        hdr["CRPIX1"] = 30.5
        hdr["CRPIX2"] = 31.0
        hdr["CRVAL1"] = tx
        hdr["CRVAL2"] = ty
        hdr["CDELT1"] = 0.504043579
        hdr["CDELT2"] = 0.504043579
        hdr["DSUN_OBS"] = 1.5209389721297412e11
        hdr["RSUN_OBS"] = 944.0
        hdr["DATE-OBS"] = "2025-07-31T17:40:00"
        return hdr

    def test_mu_estimation_disk_center_and_off_center(self) -> None:
        hdr_center = self._hmi_header(0.0, 0.0)
        self.assertAlmostEqual(estimate_mu_from_header(hdr_center, shape=(61, 60)), 1.0, places=5)

        # rho = 472 / 944 = 0.5 -> mu = sqrt(1 - 0.25) = sqrt(0.75)
        hdr_off = self._hmi_header(472.0, 0.0)
        self.assertAlmostEqual(estimate_mu_from_header(hdr_off, shape=(61, 60)), math.sqrt(0.75), places=4)

    def test_pixel_area_no_half_scale_bug(self) -> None:
        hdr = self._hmi_header(0.0, 0.0)
        px_km2 = pixel_area_km2(hdr, mu=1.0)
        # 210 pixels at exact CDELT=0.504043579 and ~737.37 km/arcsec -> ~2.90e7 km^2
        total_210_km2 = 210 * px_km2
        self.assertAlmostEqual(total_210_km2 / 1e7, 2.9009, places=3)

        # Foreshortening correction scales by 1/mu
        px_km2_mu05 = pixel_area_km2(hdr, mu=0.5)
        self.assertAlmostEqual(px_km2_mu05, 2.0 * px_km2, places=6)

    def test_hmi_segmentation_disjoint_masks(self) -> None:
        hdr = self._hmi_header(0.0, 0.0)
        img = np.full((61, 60), 44500.0)
        img[20:30, 20:30] = 15000.0  # Umbra (~0.337 * I_QS)
        img[18:20, 20:30] = 32000.0  # Penumbra (~0.719 * I_QS)

        res = segment_hmi_continuum(img, hdr, umbra_thresh=0.45, penumbra_thresh=0.85)
        self.assertEqual(res["umbra_pixels"], 100)
        self.assertEqual(res["penumbra_pixels"], 20)
        self.assertEqual(res["total_pixels"], 120)
        self.assertFalse(np.any(res["umbra_mask"] & res["penumbra_mask"]))

    def test_suit_mask_directions_exptime_and_quality_flag(self) -> None:
        hdr = fits.Header()
        hdr["INSTRUME"] = "SUIT"
        hdr["TELESCOP"] = "Aditya-L1"
        hdr["FILTER"] = "NB04"
        hdr["EXPTIME"] = 2.0
        hdr["CDELT1"] = 0.7
        hdr["CDELT2"] = 0.7
        hdr["DATE-OBS"] = "2025-07-31T17:40:06"

        # Quiet Sun rate = 7200 DN/s -> 14400 counts at exptime=2.0
        rate = np.full((50, 50), 7200.0)
        rate[10:15, 10:15] = 5600.0   # Dark core: 5600/7200 = 0.778 <= 0.85
        rate[20:30, 20:30] = 11000.0  # Bright plage: 11000/7200 = 1.528 >= 1.25
        counts = rate * 2.0

        res = segment_suit_mg2(counts, hdr, umbra_thresh=0.85, plage_thresh=1.25)
        self.assertEqual(res["instrument"], "SUIT_MgII_h")
        self.assertEqual(res["umbra_pixels"], 25)
        self.assertEqual(res["plage_pixels"], 100)
        self.assertTrue(res["quality_ok"])
        self.assertGreater(res["excess_emission_norm"], 50.0)

        # Partial coverage dropout should trigger quality_ok=False
        counts_bad = counts.copy()
        counts_bad[:, :25] = 0.0
        res_bad = segment_suit_mg2(counts_bad, hdr)
        self.assertFalse(res_bad["quality_ok"])

    def test_load_fits_from_bytes(self) -> None:
        hdr = self._hmi_header()
        arr = np.ones((20, 20), dtype=np.float32) * 44000.0
        buf = io.BytesIO()
        fits.PrimaryHDU(data=arr, header=hdr).writeto(buf)
        loaded_arr, loaded_hdr = load_fits_image(buf.getvalue())
        self.assertEqual(loaded_arr.shape, (20, 20))
        self.assertEqual(loaded_hdr["DATE-OBS"], "2025-07-31T17:40:00")

    def test_crop_pixel_box_updates_wcs_crpix(self) -> None:
        hdr = self._hmi_header(tx=0.0, ty=0.0)
        arr = np.zeros((61, 60), dtype=np.float64)
        cropped, new_hdr = crop_pixel_box(arr, hdr, 10, 40, 20, 50)
        self.assertEqual(cropped.shape, (30, 30))
        self.assertAlmostEqual(new_hdr["CRPIX1"], hdr["CRPIX1"] - 20)
        self.assertAlmostEqual(new_hdr["CRPIX2"], hdr["CRPIX2"] - 10)
        self.assertEqual(new_hdr["NAXIS1"], 30)
        self.assertEqual(new_hdr["NAXIS2"], 30)

    def test_compressed_hdu_merges_primary_metadata(self) -> None:
        primary_hdr = fits.Header()
        primary_hdr["INSTRUME"] = "SUIT"
        primary_hdr["TELESCOP"] = "Aditya-L1"
        primary_hdr["DATE-OBS"] = "2025-07-31T17:40:06"
        comp_hdu = fits.CompImageHDU(data=np.full((16, 16), 7200.0, dtype=np.float32))
        hdul = fits.HDUList([fits.PrimaryHDU(header=primary_hdr), comp_hdu])
        buf = io.BytesIO()
        hdul.writeto(buf)
        arr, hdr = load_fits_image(buf.getvalue())
        self.assertEqual(arr.shape, (16, 16))
        self.assertEqual(hdr["INSTRUME"], "SUIT")
        res = segment_suit_mg2(arr, hdr)
        self.assertEqual(res["instrument"], "SUIT_MgII_h")

    def test_auto_find_and_crop_sunspot_wcs(self) -> None:
        hdr = fits.Header()
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = 100
        hdr["NAXIS2"] = 100
        hdr["CRPIX1"] = 50.5
        hdr["CRPIX2"] = 50.5
        hdr["CRVAL1"] = 0.0
        hdr["CRVAL2"] = 0.0
        hdr["CDELT1"] = 2.0
        hdr["CDELT2"] = 2.0
        hdr["CROTA2"] = 180.0
        hdr["RSUN_OBS"] = 950.0

        img = np.full((100, 100), 44500.0)
        # Put a 5x5 dark sunspot centered at (y=30, x=70)
        img[28:33, 68:73] = 10000.0

        tx, ty = find_sunspot_center_arcsec(img, hdr)
        cropped, new_hdr = crop_around_helioprojective(img, hdr, tx, ty, fov_arcsec=40.0)
        self.assertEqual(cropped.shape, (20, 20))
        self.assertAlmostEqual(float(np.min(cropped)), 10000.0)
        self.assertIsNotNone(new_hdr)


class TestFeaturesAndForecasting(unittest.TestCase):
    def test_demo_pipeline_end_to_end(self) -> None:
        seq = generate_demo_sequence(n_steps=16, include_coverage_dropout=True)
        rows = []
        for item in seq:
            h = segment_hmi_continuum(item["hmi_data"], item["hmi_header"])
            u = segment_suit_mg2(item["suit_data"], item["suit_header"])
            rows.append(
                {
                    "timestamp": h["timestamp"],
                    "umbra_area_km2": h["umbra_area_km2"],
                    "total_area_km2": h["total_area_km2"],
                    "plage_total_intensity": u["plage_total_intensity"],
                    "excess_emission_norm": u["excess_emission_norm"],
                    "quality_ok": bool(h["quality_ok"] and u["quality_ok"]),
                }
            )

        df = add_rate_features(pd.DataFrame(rows))
        # Flagged frame should have NaN derivative rates
        bad_rows = df[~df["quality_ok"]]
        self.assertEqual(len(bad_rows), 1)
        self.assertTrue(bad_rows["dE_mg2_dt"].isna().all())

        exp = run_forecast_experiment(df, target_col="excess_emission_norm", n_lags=2, horizon=1)
        self.assertGreaterEqual(exp["n_samples"], 10)
        self.assertTrue(np.isfinite(exp["model_rmse"]))
        self.assertTrue(np.isfinite(exp["baseline_rmse"]))
        self.assertTrue(np.isfinite(exp["next_forecast"]))


if __name__ == "__main__":
    unittest.main()
