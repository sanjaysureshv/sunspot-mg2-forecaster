"""Streamlit application for sunspot morphodynamics and Mg II h / UV forecasting."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.demo_data import generate_demo_sequence
from src.features import add_rate_features, run_forecast_experiment
from src.segmentation import (
    crop_around_helioprojective,
    crop_pixel_box,
    extract_timestamp,
    find_sunspot_center_arcsec,
    load_fits_image,
    segment_hmi_continuum,
    segment_suit_mg2,
)
from src.ui_effects import (
    inject_halftone_and_glass_theme,
    render_glass_input_dock,
)

st.set_page_config(
    page_title="Sunspot Morphodynamics & Mg II h Forecaster | SDO/HMI & Aditya-L1 SUIT",
    page_icon=":material/wb_sunny:",
    layout="wide",
)


def _is_dark_theme() -> bool:
    """Safely detect active Streamlit theme mode."""
    try:
        return getattr(st.context.theme, "type", "light") == "dark"
    except Exception:
        return False


def _style_figure_for_theme(fig: plt.Figure, axes: Any) -> None:
    """Align Matplotlib figure colors with the active Streamlit theme."""
    dark = _is_dark_theme()
    try:
        theme = st.context.theme
        fig_bg = getattr(theme, "backgroundColor", None) or ("#000000" if dark else "#FFFFFF")
        ax_bg = getattr(theme, "secondaryBackgroundColor", None) or ("#0A0A0A" if dark else "#FFFFFF")
        fg = getattr(theme, "textColor", None) or ("#F8FAFC" if dark else "#0F172A")
        border = getattr(theme, "borderColor", None) or ("#262626" if dark else "#CBD5E1")
    except Exception:
        fig_bg = "#000000" if dark else "#FFFFFF"
        ax_bg = "#0A0A0A" if dark else "#FFFFFF"
        fg = "#F8FAFC" if dark else "#0F172A"
        border = "#262626" if dark else "#CBD5E1"

    fig.patch.set_facecolor(fig_bg)
    ax_list = list(np.ravel(axes))
    for ax in ax_list:
        ax.set_facecolor(ax_bg)
        ax.title.set_color(fg)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.tick_params(colors=fg)
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(ax_bg)
            legend.get_frame().set_edgecolor(border)
            for text in legend.get_texts():
                text.set_color(fg)

    for extra_ax in fig.axes:
        if extra_ax not in ax_list:
            extra_ax.tick_params(colors=fg)
            for spine in extra_ax.spines.values():
                spine.set_edgecolor(border)


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_demo_sequence() -> list[dict[str, Any]]:
    """Cache the built-in demo FITS sequence to keep interactions instantaneous."""
    return generate_demo_sequence()


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_demo_metrics(
    hmi_umbra_thresh: float,
    hmi_penumbra_thresh: float,
    chromo_umbra_thresh: float,
    chromo_plage_thresh: float,
    channel_override: str | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Cache segmented demo metrics and visual frames across threshold presets."""
    return _process_fits_sequence(
        _cached_demo_sequence(),
        hmi_umbra_thresh=hmi_umbra_thresh,
        hmi_penumbra_thresh=hmi_penumbra_thresh,
        chromo_umbra_thresh=chromo_umbra_thresh,
        chromo_plage_thresh=chromo_plage_thresh,
        channel_override=channel_override,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_load_fits(raw_bytes: bytes) -> tuple[np.ndarray, Any]:
    """Cache FITS decoding so uploaded files are only parsed once per session."""
    return load_fits_image(raw_bytes)


def _process_fits_sequence(
    pairs: list[dict[str, Any]],
    *,
    hmi_umbra_thresh: float,
    hmi_penumbra_thresh: float,
    chromo_umbra_thresh: float,
    chromo_plage_thresh: float,
    channel_override: str | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run calibrated segmentation across paired HMI + SUIT/AIA cutouts."""
    rows: list[dict[str, Any]] = []
    visual_frames: list[dict[str, Any]] = []

    for pair in pairs:
        hmi_min_frac = 0.45 if max(pair["hmi_data"].shape) >= 1024 else 0.8
        suit_min_frac = 0.45 if max(pair["suit_data"].shape) >= 1024 else 0.8

        hmi_res = segment_hmi_continuum(
            pair["hmi_data"],
            pair["hmi_header"],
            umbra_thresh=hmi_umbra_thresh,
            penumbra_thresh=hmi_penumbra_thresh,
            min_valid_fraction=hmi_min_frac,
        )
        uv_res = segment_suit_mg2(
            pair["suit_data"],
            pair["suit_header"],
            instrument=channel_override,
            umbra_thresh=chromo_umbra_thresh,
            plage_thresh=chromo_plage_thresh,
            min_valid_fraction=suit_min_frac,
        )

        quality_ok = bool(hmi_res["quality_ok"] and uv_res["quality_ok"])
        reasons = [r for r in (hmi_res["quality_reason"], uv_res["quality_reason"]) if r != "OK"]
        quality_reason = "; ".join(reasons) if reasons else "OK"

        rows.append(
            {
                "timestamp": hmi_res["timestamp"],
                "hmi_instrument": hmi_res["instrument"],
                "chromosphere_instrument": uv_res["instrument"],
                "exptime_s": uv_res["exptime_s"],
                "mu": hmi_res["mu"],
                "umbra_area_arcsec2": hmi_res["umbra_area_arcsec2"],
                "penumbra_area_arcsec2": hmi_res["penumbra_area_arcsec2"],
                "total_area_arcsec2": hmi_res["total_area_arcsec2"],
                "umbra_area_km2": hmi_res["umbra_area_km2"],
                "penumbra_area_km2": hmi_res["penumbra_area_km2"],
                "total_area_km2": hmi_res["total_area_km2"],
                "plage_area_arcsec2": uv_res["plage_area_arcsec2"],
                "plage_area_km2": uv_res["plage_area_km2"],
                "chromo_umbra_mean_intensity": uv_res["umbra_mean_intensity"],
                "chromo_umbra_total_intensity": uv_res["umbra_total_intensity"],
                "plage_mean_intensity": uv_res["plage_mean_intensity"],
                "plage_total_intensity": uv_res["plage_total_intensity"],
                "excess_emission_norm": uv_res["excess_emission_norm"],
                "quality_ok": quality_ok,
                "quality_reason": quality_reason,
            }
        )
        visual_frames.append({"timestamp": hmi_res["timestamp"], "hmi": hmi_res, "uv": uv_res})

    df = add_rate_features(pd.DataFrame(rows))
    return df, visual_frames


def _plot_contours(frame: dict[str, Any]) -> plt.Figure:
    """Plot HMI continuum and chromospheric segmentation contour overlays."""
    hmi = frame["hmi"]
    uv = frame["uv"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=100)

    # Left: SDO/HMI continuum normalized I / I_QS
    hmi_norm = hmi["normalized_image"]
    hmi_stride = max(1, max(hmi_norm.shape) // 512)
    hmi_disp = hmi_norm[::hmi_stride, ::hmi_stride]
    hmi_spot_disp = hmi["total_spot_mask"][::hmi_stride, ::hmi_stride]
    hmi_umbra_disp = hmi["umbra_mask"][::hmi_stride, ::hmi_stride]

    im0 = axes[0].imshow(hmi_disp, origin="lower", cmap="gray", vmin=0.2, vmax=1.1)
    if np.any(hmi_spot_disp):
        axes[0].contour(hmi_spot_disp.astype(float), levels=[0.5], colors=["#f59e0b"], linewidths=1.2)
    if np.any(hmi_umbra_disp):
        axes[0].contour(hmi_umbra_disp.astype(float), levels=[0.5], colors=["#ef4444"], linewidths=1.4)
    axes[0].set_title(
        f"SDO/HMI Continuum ($I/I_{{QS}}$)\n$\\mu={hmi['mu']:.2f}$, Umbra={hmi['umbra_area_km2']:.2e} km$^2$",
        fontsize=10,
    )
    axes[0].set_xlabel("X [px]")
    axes[0].set_ylabel("Y [px]")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Right: Chromosphere normalized I / I_QS
    uv_norm = uv["normalized_image"]
    uv_stride = max(1, max(uv_norm.shape) // 512)
    uv_disp = uv_norm[::uv_stride, ::uv_stride]
    uv_umbra_disp = uv["umbra_mask"][::uv_stride, ::uv_stride]
    uv_plage_disp = uv["plage_mask"][::uv_stride, ::uv_stride]

    im1 = axes[1].imshow(uv_disp, origin="lower", cmap="magma", vmin=0.5, vmax=2.2)
    if np.any(uv_umbra_disp):
        axes[1].contour(uv_umbra_disp.astype(float), levels=[0.5], colors=["#38bdf8"], linewidths=1.3)
    if np.any(uv_plage_disp):
        axes[1].contour(uv_plage_disp.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.2)
    axes[1].set_title(
        f"{uv['instrument']} ($I/I_{{QS}}$)\nPlage={uv['plage_area_km2']:.2e} km$^2$, Flag={uv['quality_reason']}",
        fontsize=10,
    )
    axes[1].set_xlabel("X [px]")
    axes[1].set_ylabel("Y [px]")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    _style_figure_for_theme(fig, axes)
    fig.tight_layout()
    return fig


def _plot_evolution(df: pd.DataFrame) -> plt.Figure:
    """Plot sunspot area morphodynamics and chromospheric emission over time."""
    plot_df = df.copy()
    plot_df["dt"] = pd.to_datetime(plot_df["timestamp"], utc=True, errors="coerce")
    x_vals = plot_df["dt"] if plot_df["dt"].notna().all() else np.arange(len(plot_df))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), dpi=100)

    # Morphodynamics
    if "umbra_area_km2" in plot_df.columns:
        axes[0].plot(x_vals, plot_df["umbra_area_km2"], marker="o", label="Umbra ($km^2$)", color="#ef4444")
    if "penumbra_area_km2" in plot_df.columns:
        axes[0].plot(x_vals, plot_df["penumbra_area_km2"], marker="s", label="Penumbra ($km^2$)", color="#f59e0b")
    if "total_area_km2" in plot_df.columns:
        axes[0].plot(x_vals, plot_df["total_area_km2"], marker="^", label="Total Spot ($km^2$)", color="#60A5FA")
    axes[0].set_title("Sunspot Morphodynamics ($\\mu$-Corrected Area)")
    axes[0].set_ylabel("Area ($\\mathrm{km}^2$)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Chromospheric Emission
    clean_mask = plot_df["quality_ok"].astype(bool) if "quality_ok" in plot_df.columns else np.ones(len(plot_df), dtype=bool)
    em_col = "excess_emission_norm" if "excess_emission_norm" in plot_df.columns else "plage_total_intensity"
    if em_col in plot_df.columns:
        axes[1].plot(
            x_vals[clean_mask],
            plot_df.loc[clean_mask, em_col],
            marker="o",
            color="#A78BFA",
            label="Valid Frames",
        )
        if (~clean_mask).any():
            axes[1].scatter(
                x_vals[~clean_mask],
                plot_df.loc[~clean_mask, em_col],
                color="#dc2626",
                marker="x",
                s=70,
                zorder=5,
                label="Flagged Coverage Dropout",
            )
    axes[1].set_title("Chromospheric / UV Excess Emission")
    axes[1].set_ylabel(em_col)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    _style_figure_for_theme(fig, axes)
    fig.tight_layout()
    return fig


def _plot_forecast(exp: dict[str, Any]) -> plt.Figure:
    """Plot time-ordered validation forecast vs. persistence baseline."""
    eval_df = exp["eval_df"].copy()
    x_labels = [str(ts)[:16] for ts in eval_df["target_timestamp"]]
    x_idx = np.arange(len(eval_df))

    actual_color = "#F8FAFC" if _is_dark_theme() else "#0F172A"
    fig, ax = plt.subplots(figsize=(9.0, 3.4), dpi=100)
    ax.plot(x_idx, eval_df["actual"], marker="o", linewidth=2, color=actual_color, label="Actual")
    ax.plot(x_idx, eval_df["ridge_pred"], marker="s", linestyle="--", color="#EA580C", label="Ridge Forecast")
    ax.plot(
        x_idx,
        eval_df["persistence_pred"],
        marker="^",
        linestyle=":",
        color="#64748b",
        label="Persistence Baseline",
    )

    # Append upcoming horizon forecast point
    next_x = len(eval_df)
    ax.scatter([next_x], [exp["next_forecast"]], color="#EA580C", s=85, zorder=5, label="Next Horizon (Ridge)")
    ax.scatter([next_x], [exp["persistence_next"]], color="#64748b", marker="^", s=70, zorder=5, label="Next Horizon (Persist)")

    ax.set_xticks(list(x_idx) + [next_x])
    ax.set_xticklabels(x_labels + [f"+{exp['horizon']} step"], rotation=25, ha="right", fontsize=8)
    ax.set_title(f"Time-Ordered Forecast Evaluation: {exp['target_col']}")
    ax.set_ylabel(exp["target_col"])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    _style_figure_for_theme(fig, ax)
    fig.tight_layout()
    return fig


def _build_forecast_narrative(df: pd.DataFrame, exp: dict[str, Any]) -> tuple[str, str]:
    """Generate simple and detailed interpretation paragraphs for the forecast and data."""
    clean_df = df[df["quality_ok"].astype(bool)].reset_index(drop=True) if "quality_ok" in df.columns else df.reset_index(drop=True)
    n_total = len(df)
    n_clean = len(clean_df)
    n_flagged = n_total - n_clean

    target_labels = {
        "excess_emission_norm": "chromospheric/UV excess emission",
        "plage_total_intensity": "total plage intensity",
        "total_area_km2": "total sunspot area (km²)",
        "umbra_area_km2": "sunspot umbral area (km²)",
    }
    target_name = target_labels.get(exp["target_col"], exp["target_col"])

    next_val = exp["next_forecast"]
    persist_val = exp["persistence_next"]
    pct_diff = ((next_val - persist_val) / abs(persist_val) * 100.0) if persist_val != 0 else 0.0
    if abs(pct_diff) < 1.0:
        direction_phrase = "remain nearly steady"
    elif pct_diff > 0:
        direction_phrase = f"increase by about {pct_diff:.1f}%"
    else:
        direction_phrase = f"decrease by about {abs(pct_diff):.1f}%"

    skill_pct = exp["rmse_skill"] * 100.0 if np.isfinite(exp["rmse_skill"]) else float("nan")
    if exp["model_rmse"] < exp["baseline_rmse"]:
        perf_simple = (
            f"On the validation window, the Ridge model outperformed the persistence baseline "
            f"(RMSE {exp['model_rmse']:.3g} vs. {exp['baseline_rmse']:.3g}, +{skill_pct:.1f}% skill)."
        )
    else:
        perf_simple = (
            f"On the validation window, the simple persistence baseline ('next step = current value') "
            f"beat the Ridge model (RMSE {exp['baseline_rmse']:.3g} vs. {exp['model_rmse']:.3g}, "
            f"skill {skill_pct:.1f}%), because only {exp['n_train']} training sample(s) were available after lagging."
        )

    area_summary = ""
    if "total_area_km2" in clean_df.columns and n_clean >= 2:
        a0 = float(clean_df["total_area_km2"].iloc[0])
        a1 = float(clean_df["total_area_km2"].iloc[-1])
        a_pct = ((a1 - a0) / a0 * 100.0) if a0 > 0 else 0.0
        trend_word = "shrank (decayed)" if a1 < a0 else "grew"
        area_summary = (
            f" Across the observed window, total sunspot area {trend_word} from {a0:.3g} km² "
            f"to {a1:.3g} km² ({a_pct:+.1f}%)."
        )

    simple_text = (
        f"**In Simple Terms:** Based on the latest measurements, the Ridge model predicts that "
        f"**{target_name}** will **{direction_phrase}** at the next +{exp['horizon']} step "
        f"(`{next_val:.3g}` vs. current `{persist_val:.3g}`). {perf_simple}{area_summary}"
    )

    # Detailed technical breakdown
    details: list[str] = []
    if "timestamp" in clean_df.columns and n_clean >= 1:
        t_start = str(clean_df["timestamp"].iloc[0])[:16]
        t_end = str(clean_df["timestamp"].iloc[-1])[:16]
        details.append(f"**Time Span & Quality:** {n_clean}/{n_total} valid frames from `{t_start}` to `{t_end}` ({n_flagged} flagged).")

    if "mu" in clean_df.columns and clean_df["mu"].notna().any():
        details.append(
            f"**Heliocentric Viewing (μ = cos θ):** Spanned `{clean_df['mu'].min():.2f}` to `{clean_df['mu'].max():.2f}`, "
            "with all pixel areas de-projected by `1/μ`."
        )

    if "umbra_area_km2" in clean_df.columns and n_clean >= 2:
        u0 = float(clean_df["umbra_area_km2"].iloc[0])
        u1 = float(clean_df["umbra_area_km2"].iloc[-1])
        u_pct = ((u1 - u0) / u0 * 100.0) if u0 > 0 else 0.0
        details.append(f"**Umbral Evolution:** Moved from `{u0:.3g}` km² to `{u1:.3g}` km² (`{u_pct:+.1f}%`).")

    if "excess_emission_norm" in clean_df.columns and n_clean >= 2:
        e0 = float(clean_df["excess_emission_norm"].iloc[0])
        e1 = float(clean_df["excess_emission_norm"].iloc[-1])
        e_max = float(clean_df["excess_emission_norm"].max())
        inst = clean_df["chromosphere_instrument"].iloc[0] if "chromosphere_instrument" in clean_df.columns else "chromosphere"
        details.append(
            f"**Chromospheric / UV Excess ({inst}):** Changed from `{e0:.3g}` to `{e1:.3g}` (peak `{e_max:.3g}`)."
        )

    if "timestamp" in df.columns and df["timestamp"].duplicated().any():
        details.append(
            "**Data Hygiene Note:** Duplicate timestamp(s) detected in the sequence, which leave finite-difference rates "
            "(`dA_u_dt`, `dA_total_dt`, `dE_mg2_dt`) undefined at those rows and reduce effective training samples."
        )

    details.append(
        f"**Model Validation Setup:** Time-ordered split with `{exp['n_train']}` training and `{exp['n_test']}` validation "
        f"sample(s) (`n_lags={exp['n_lags']}`, `horizon={exp['horizon']}`, `alpha={exp['alpha']:.1f}`), achieving "
        f"MAE `{exp['model_mae']:.3g}` and RMSE `{exp['model_rmse']:.3g}` vs. persistence RMSE `{exp['baseline_rmse']:.3g}`."
    )

    detailed_text = " ".join(details)
    return simple_text, detailed_text


@st.fragment
def _render_contour_fragment(visual_frames: list[dict[str, Any]]) -> None:
    """Render frame selector and contour overlay in an isolated fast fragment."""
    with st.container(border=True):
        if len(visual_frames) > 1:
            default_idx = (len(visual_frames) - 1) // 2
            if not visual_frames[default_idx]["uv"].get("quality_ok", True):
                valid_indices = [
                    i for i, f in enumerate(visual_frames) if f["uv"].get("quality_ok", True)
                ]
                if valid_indices:
                    default_idx = min(valid_indices, key=lambda i: abs(i - default_idx))
            frame_idx = st.slider("Inspect frame", 0, len(visual_frames) - 1, default_idx)
        else:
            frame_idx = 0
        st.pyplot(
            _plot_contours(visual_frames[frame_idx]),
            clear_figure=True,
            alt="Paired SDO/HMI continuum and chromospheric segmentation contour overlays for the selected frame.",
        )


def main() -> None:
    inject_halftone_and_glass_theme()

    input_options = ["Built-in Demo Sequence", "Upload Paired FITS Cutouts", "Upload Processed CSV"]
    st.session_state.setdefault("input_source", input_options[0])

    dock_choice = render_glass_input_dock(st.session_state["input_source"])
    if dock_choice != st.session_state.get("_last_dock_source"):
        st.session_state["_last_dock_source"] = dock_choice
        if dock_choice in input_options and dock_choice != st.session_state["input_source"]:
            st.session_state["input_source"] = dock_choice
            st.rerun()

    st.title("Sunspot morphodynamics & Mg II h forecaster", icon=":material/wb_sunny:")
    st.caption(
        "Predictive modeling of SDO/HMI continuum area evolution ($dA_u/dt$, $dA_{\\mathrm{total}}/dt$) "
        "and Aditya-L1 SUIT NB04 / AIA 1600 Å chromospheric emission ($dE/dt$) against a persistence baseline."
    )

    st.info(
        "Instrument metadata (`SUIT_MgII_h` vs. `AIA_1600A`) and WCS plate scales are kept strictly separate. "
        "Continuum and UV/chromospheric intensity track active-region area and emission evolution; "
        "they do not predict exact flare timing or magnitude.",
        title="Calibration and scope note",
        icon=":material/info:",
    )

    with st.sidebar:
        st.header("1. Data input", icon=":material/upload_file:")
        sidebar_choice = st.radio(
            "Input source",
            input_options,
            index=input_options.index(st.session_state["input_source"]),
        )
        if sidebar_choice != st.session_state["input_source"]:
            st.session_state["input_source"] = sidebar_choice
            st.session_state["_last_dock_source"] = sidebar_choice
            st.rerun()
        source_mode = st.session_state["input_source"]

        st.header("2. Segmentation & calibration", icon=":material/tune:")
        hmi_umbra_thresh = st.slider("HMI Umbra ($I / I_{QS} \\le$)", 0.25, 0.65, 0.45, 0.01)
        hmi_penumbra_thresh = st.slider("HMI Penumbra ($I / I_{QS} \\le$)", 0.65, 0.95, 0.85, 0.01)

        channel_choice = st.selectbox(
            "Chromosphere channel metadata",
            ["Auto-detect from FITS", "SUIT_MgII_h", "AIA_1600A"],
        )
        channel_override = None if channel_choice == "Auto-detect from FITS" else channel_choice

        chromo_umbra_thresh = st.slider("Chromosphere Dark Core ($I / I_{QS} \\le$)", 0.50, 0.95, 0.85, 0.01)
        chromo_plage_thresh = st.slider("Chromosphere Plage ($I / I_{QS} \\ge$)", 1.05, 1.80, 1.25, 0.05)

        st.header("3. Forecast settings", icon=":material/analytics:")
        target_col = st.selectbox(
            "Forecast target",
            ["excess_emission_norm", "plage_total_intensity", "total_area_km2", "umbra_area_km2"],
        )
        n_lags = st.slider("Lookback lags", 1, 4, 2)
        horizon = st.slider("Forecast horizon (steps)", 1, 4, 1)
        ridge_alpha = st.slider("Ridge regularization (alpha)", 0.1, 20.0, 1.0, 0.1)

    visual_frames: list[dict[str, Any]] = []
    df: pd.DataFrame | None = None

    if source_mode == "Built-in Demo Sequence":
        df, visual_frames = _cached_demo_metrics(
            hmi_umbra_thresh=hmi_umbra_thresh,
            hmi_penumbra_thresh=hmi_penumbra_thresh,
            chromo_umbra_thresh=chromo_umbra_thresh,
            chromo_plage_thresh=chromo_plage_thresh,
            channel_override=channel_override,
        )

    elif source_mode == "Upload Paired FITS Cutouts":
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            hmi_files = st.file_uploader(
                "SDO/HMI Continuum Cutouts (.fits)",
                type=["fits", "fts"],
                accept_multiple_files=True,
            )
        with col_u2:
            uv_files = st.file_uploader(
                "SUIT NB04 or AIA 1600 Å Cutouts (.fits)",
                type=["fits", "fts"],
                accept_multiple_files=True,
            )

        if not hmi_files or not uv_files:
            st.warning("Upload matching lists of HMI and SUIT/AIA cutout FITS files (sorted by filename/timestamp).")
            st.stop()

        hmi_loaded = []
        for hf in hmi_files:
            h_data, h_hdr = _cached_load_fits(hf.getvalue())
            ts = extract_timestamp(h_hdr)
            hmi_loaded.append((pd.to_datetime(ts, utc=True, errors="coerce"), hf.name, h_data, h_hdr))

        uv_loaded = []
        for uf in uv_files:
            u_data, u_hdr = _cached_load_fits(uf.getvalue())
            if u_hdr is not None and "FILENAME" not in u_hdr:
                u_hdr = u_hdr.copy()
                u_hdr["FILENAME"] = uf.name
            ts = extract_timestamp(u_hdr)
            uv_loaded.append((pd.to_datetime(ts, utc=True, errors="coerce"), uf.name, u_data, u_hdr))

        hmi_loaded.sort(key=lambda item: (pd.isna(item[0]), item[0], item[1]))
        uv_loaded.sort(key=lambda item: (pd.isna(item[0]), item[0], item[1]))

        if len(hmi_loaded) != len(uv_loaded):
            st.error(f"File count mismatch: {len(hmi_loaded)} HMI file(s) vs. {len(uv_loaded)} chromospheric file(s).")
            st.stop()

        hmi_ts_list = [extract_timestamp(item[3]) for item in hmi_loaded]
        if len(set(hmi_ts_list)) < len(hmi_ts_list):
            st.warning(
                "Duplicate HMI observation timestamp(s) detected in your upload. "
                "Duplicate frames produce NaN rate derivatives (`dA/dt`, `dE/dt`) and distort lag features."
            )

        raw_pairs = [
            {
                "hmi_data": h_item[2],
                "hmi_header": h_item[3],
                "suit_data": u_item[2],
                "suit_header": u_item[3],
            }
            for h_item, u_item in zip(hmi_loaded, uv_loaded)
        ]

        is_full_disk = any(
            max(p["hmi_data"].shape) >= 1024 or max(p["suit_data"].shape) >= 1024
            for p in raw_pairs
        )

        with st.expander("Crop Full-Disk FITS to Active Region (Optional)", expanded=is_full_disk):
            crop_options = [
                "Auto-center on darkest sunspot (WCS FOV)",
                "Manual pixel box",
                "No crop",
            ]
            crop_mode = st.radio(
                "Cropping mode",
                crop_options,
                index=0 if is_full_disk else 2,
            )

            if crop_mode == "Auto-center on darkest sunspot (WCS FOV)":
                fov_arcsec = st.slider("Cutout field of view (arcsec)", 60, 320, 160, 20)
            elif crop_mode == "Manual pixel box":
                c_hmi, c_uv = st.columns(2)
                with c_hmi:
                    st.caption("HMI pixel box `[y0:y1, x0:x1]`")
                    h_y0 = st.number_input("HMI y0", min_value=0, value=2767, step=10)
                    h_y1 = st.number_input("HMI y1", min_value=1, value=2828, step=10)
                    h_x0 = st.number_input("HMI x0", min_value=0, value=1520, step=10)
                    h_x1 = st.number_input("HMI x1", min_value=1, value=1580, step=10)
                with c_uv:
                    st.caption("Chromosphere (SUIT/AIA) pixel box `[y0:y1, x0:x1]`")
                    u_y0 = st.number_input("UV y0", min_value=0, value=700, step=10)
                    u_y1 = st.number_input("UV y1", min_value=1, value=1000, step=10)
                    u_x0 = st.number_input("UV x0", min_value=0, value=1900, step=10)
                    u_x1 = st.number_input("UV x1", min_value=1, value=2100, step=10)

        if crop_mode == "Auto-center on darkest sunspot (WCS FOV)":
            pairs = []
            try:
                for p in raw_pairs:
                    tx, ty = find_sunspot_center_arcsec(p["hmi_data"], p["hmi_header"])
                    ch_data, ch_hdr = crop_around_helioprojective(
                        p["hmi_data"], p["hmi_header"], tx, ty, fov_arcsec=float(fov_arcsec)
                    )
                    cu_data, cu_hdr = crop_around_helioprojective(
                        p["suit_data"], p["suit_header"], tx, ty, fov_arcsec=float(fov_arcsec)
                    )
                    pairs.append({"hmi_data": ch_data, "hmi_header": ch_hdr, "suit_data": cu_data, "suit_header": cu_hdr})
            except ValueError as err:
                st.error(f"Auto-crop error: {err}")
                st.stop()
        elif crop_mode == "Manual pixel box":
            pairs = []
            try:
                for p in raw_pairs:
                    ch_data, ch_hdr = crop_pixel_box(p["hmi_data"], p["hmi_header"], h_y0, h_y1, h_x0, h_x1)
                    cu_data, cu_hdr = crop_pixel_box(p["suit_data"], p["suit_header"], u_y0, u_y1, u_x0, u_x1)
                    pairs.append({"hmi_data": ch_data, "hmi_header": ch_hdr, "suit_data": cu_data, "suit_header": cu_hdr})
            except ValueError as err:
                st.error(f"Crop box error: {err}")
                st.stop()
        else:
            pairs = raw_pairs
            if is_full_disk:
                st.warning(
                    "Full-disk FITS detected (>=1024 px). Choose an active-region crop mode above "
                    "so I_QS, umbra, and plage measure your active region rather than the entire disk."
                )

        df, visual_frames = _process_fits_sequence(
            pairs,
            hmi_umbra_thresh=hmi_umbra_thresh,
            hmi_penumbra_thresh=hmi_penumbra_thresh,
            chromo_umbra_thresh=chromo_umbra_thresh,
            chromo_plage_thresh=chromo_plage_thresh,
            channel_override=channel_override,
        )

    else:  # Upload Processed CSV
        csv_file = st.file_uploader("Upload processed time-series CSV", type=["csv"])
        if csv_file is None:
            st.warning("Upload a CSV containing `timestamp`, area/emission columns, and optional `quality_ok`.")
            st.stop()
        raw_df = pd.read_csv(csv_file)
        if "timestamp" not in raw_df.columns:
            st.error("Uploaded CSV must include a `timestamp` column.")
            st.stop()
        df = add_rate_features(raw_df)

    assert df is not None

    # Check mixed chromospheric instruments if uploaded
    if "chromosphere_instrument" in df.columns and df["chromosphere_instrument"].nunique() > 1:
        st.error(
            "Multiple chromospheric instruments detected in the same series: "
            f"{df['chromosphere_instrument'].unique().tolist()}. Keep SUIT_MgII_h and AIA_1600A separate."
        )
        st.stop()

    # 1. Forecast Summary KPIs
    st.subheader("Forecast summary vs. persistence baseline", icon=":material/analytics:")
    if len(df) < 3:
        st.info(
            "Upload at least 3 valid time steps to run time-ordered forecasting; "
            "showing segmentation and single-frame metrics below."
        )
        exp = None
    elif target_col not in df.columns:
        st.warning(f"Selected target `{target_col}` is not present in this dataset.")
        exp = None
    else:
        try:
            exp = run_forecast_experiment(
                df,
                target_col=target_col,
                n_lags=n_lags,
                horizon=horizon,
                alpha=ridge_alpha,
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                f"Next horizon forecast (+{horizon})",
                f"{exp['next_forecast']:.3g}",
                border=True,
                height="stretch",
            )
            k2.metric(
                "Persistence next",
                f"{exp['persistence_next']:.3g}",
                border=True,
                height="stretch",
            )
            k3.metric(
                "Validation RMSE (Ridge vs. persist)",
                f"{exp['model_rmse']:.3g}",
                delta=f"Persist: {exp['baseline_rmse']:.3g}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            skill_delta = f"{exp['rmse_skill'] * 100:+.1f}% RMSE skill" if np.isfinite(exp["rmse_skill"]) else "RMSE skill: N/A"
            k4.metric(
                "Validation MAE / RMSE skill",
                f"{exp['model_mae']:.3g}",
                delta=skill_delta,
                delta_color="normal",
                border=True,
                height="stretch",
            )
            simple_summary, detailed_summary = _build_forecast_narrative(df, exp)
            with st.container(border=True):
                st.markdown(simple_summary)
                with st.expander("Detailed data & forecast analysis", expanded=True, icon=":material/description:"):
                    st.markdown(detailed_summary)
        except ValueError as err:
            st.warning(str(err))
            exp = None

    # 2. Essential Plots
    if visual_frames:
        st.subheader("Segmentation contour overlay", icon=":material/compare:")
        _render_contour_fragment(visual_frames)

    st.subheader("Morphodynamics & chromospheric emission", icon=":material/timeline:")
    if len(df) < 2:
        st.info(
            "Upload 2 or more paired timestamps to plot sunspot area and chromospheric "
            "emission trends over time (currently 1 timestamp loaded)."
        )
    else:
        with st.container(border=True):
            st.pyplot(
                _plot_evolution(df),
                clear_figure=True,
                alt="Sunspot umbral, penumbral, and total area alongside chromospheric excess emission over time.",
            )

    if exp is not None:
        st.subheader("Forecast vs. persistence baseline", icon=":material/show_chart:")
        with st.container(border=True):
            st.pyplot(
                _plot_forecast(exp),
                clear_figure=True,
                alt=f"Time-ordered validation comparing actual {exp['target_col']} against Ridge and persistence predictions.",
            )

    # 3. Focused Metrics Table & CSV Export
    st.subheader("Active-region evolution metrics", icon=":material/table_chart:")
    preferred_cols = [
        "timestamp",
        "chromosphere_instrument",
        "quality_ok",
        "quality_reason",
        "mu",
        "umbra_area_arcsec2",
        "total_area_arcsec2",
        "umbra_area_km2",
        "penumbra_area_km2",
        "total_area_km2",
        "plage_area_km2",
        "plage_mean_intensity",
        "plage_total_intensity",
        "excess_emission_norm",
        "dA_u_dt",
        "dA_total_dt",
        "dE_mg2_dt",
    ]
    display_cols = [c for c in preferred_cols if c in df.columns]
    st.dataframe(
        df[display_cols],
        hide_index=True,
        alt="Active-region measurements including mu, areas, intensities, quality flags, and temporal rate features.",
    )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download time-series metrics CSV",
        data=csv_bytes,
        file_name="sunspot_mg2_evolution_metrics.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )


if __name__ == "__main__":
    main()
