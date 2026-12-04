"""Lightweight AMOLED liquid-glass styling, ThreeUI PredictiveArc bottom background, and top input dock."""

from __future__ import annotations

import streamlit as st

_BG_CSS = """
html, body {
  background-color: #000000 !important;
}
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .stMain,
[data-testid="stHeader"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
section.main,
section.stMain {
  background: transparent !important;
  background-color: transparent !important;
}
[data-testid="stAppViewContainer"] {
  position: relative;
  z-index: 1;
  height: 100vh !important;
  max-height: 100vh !important;
  overflow: hidden !important;
}
[data-testid="stMain"] {
  height: 100vh !important;
  max-height: 100vh !important;
  overflow-y: auto !important;
}
/* Rounded liquid-glass boxes letting the bottom PredictiveArc halo bleed softly through */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
[data-testid="stExpander"],
[data-testid="stAlert"],
[data-testid="stDataFrame"],
[data-testid="stFileUploaderDropzone"] {
  border-radius: 20px !important;
  background: linear-gradient(145deg, rgba(16, 17, 22, 0.52), rgba(7, 8, 10, 0.64)) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.12),
    0 8px 24px rgba(0, 0, 0, 0.45) !important;
}
[data-testid="stImage"] img {
  border-radius: 16px !important;
}
[data-testid="stSidebar"] {
  height: 100vh !important;
  max-height: 100vh !important;
  overflow: hidden !important;
}
[data-testid="stSidebarContent"],
[data-testid="stSidebar"] > div:first-child {
  height: 100% !important;
  max-height: 100vh !important;
  overflow-y: auto !important;
  background: rgba(6, 7, 10, 0.66) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.12) !important;
}
/* Dark orange accent for sliders & rounded pill buttons */
[data-testid="stSlider"] [role="slider"] {
  background-color: #EA580C !important;
  border-color: #FDBA74 !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"] {
  color: #FB923C !important;
}
.stButton > button,
.stDownloadButton > button {
  border-radius: 999px !important;
}
"""

_BG_HTML = """<div id="solar-bg-anchor" style="display:none;"></div>"""

# Exact ThreeUI PredictiveArcCanvas algorithm (predictiveArcRenderer.ts + PredictiveArcCanvas.tsx)
# configured with mode="dark", speed=0.93, hue=144, saturation=0.70, brightness=1.16,
# anchored cleanly at the bottom of the viewport with fine grain and wider halo spread.
_BG_JS = """
export default function () {
  const existing = document.getElementById("solar-bg-canvas");
  if (existing) return;

  const OPTIONS = {
    mode: "dark",
    speed: 0.93,
    spacing: 3.5,
    dotSize: 2.7,
    archPeakRatio: 0.69,
    archHeight: 0.44,
    archWidthScale: 1.48,
    thickness: 1.65,
    brightness: 1.16,
    hue: 144,
    saturation: 0.70,
  };

  const canvas = document.createElement("canvas");
  canvas.id = "solar-bg-canvas";
  canvas.dataset.effect = "predictive-arc";
  canvas.style.cssText =
    `position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;` +
    `opacity:0.62;mix-blend-mode:screen;` +
    `filter:hue-rotate(${OPTIONS.hue}deg) saturate(${OPTIONS.saturation});`;
  document.body.prepend(canvas);

  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) return;

  // Precompute 128-entry color LUT matching predictiveArcRenderer.ts (dark mode + brightness 1.16)
  const PALETTE_STEPS = 128;
  const palette = new Array(PALETTE_STEPS);
  for (let i = 0; i < PALETTE_STEPS; i += 1) {
    const intensity = i / (PALETTE_STEPS - 1);
    let r = Math.min(255, 60 * intensity + 100 * Math.pow(intensity, 3));
    let g = Math.min(255, 20 * intensity + 60 * Math.pow(intensity, 4));
    let b = Math.min(255, 120 * intensity + 135 * Math.pow(intensity, 2));
    if (intensity > 0.7) {
      const coreBoost = (intensity - 0.7) * 3.3;
      r = Math.min(255, r + 150 * coreBoost);
      g = Math.min(255, g + 150 * coreBoost);
      b = Math.min(255, b + 150 * coreBoost);
    }
    const rf = Math.min(255, Math.floor(r * OPTIONS.brightness));
    const gf = Math.min(255, Math.floor(g * OPTIONS.brightness));
    const bf = Math.min(255, Math.floor(b * OPTIONS.brightness));
    palette[i] = `rgb(${rf}, ${gf}, ${bf})`;
  }

  let width = 1;
  let height = 1;
  let time = 0;

  const resize = () => {
    width = Math.max(1, window.innerWidth);
    height = Math.max(1, window.innerHeight);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  };
  window.addEventListener("resize", resize);
  resize();

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let raf = 0;
  let lastDraw = 0;

  const render = (now) => {
    if (!document.getElementById("solar-bg-canvas")) return;
    if (!document.hidden && (now - lastDraw >= 30 || lastDraw === 0)) {
      lastDraw = now;
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);

      if (!reduceMotion) {
        time += 0.015 * OPTIONS.speed;
      }

      const centerX = width * 0.5;
      const archPeakY = height * OPTIONS.archPeakRatio;
      const archWidth = width * OPTIONS.archWidthScale;
      const archHeight = height * OPTIONS.archHeight;

      ctx.globalCompositeOperation = "lighter";

      // Broad atmospheric halo behind the bottom arc (spread intensity prior to grain)
      const haloR = Math.max(width * 0.56, height * 0.58);
      const haloGrad = ctx.createRadialGradient(
        centerX,
        archPeakY + height * 0.06,
        haloR * 0.04,
        centerX,
        archPeakY + height * 0.06,
        haloR
      );
      haloGrad.addColorStop(0.0, "rgba(125, 65, 225, 0.24)");
      haloGrad.addColorStop(0.35, "rgba(92, 34, 175, 0.14)");
      haloGrad.addColorStop(0.7, "rgba(48, 16, 105, 0.05)");
      haloGrad.addColorStop(1.0, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = haloGrad;
      ctx.fillRect(0, Math.max(0, archPeakY - haloR * 0.85), width, height);

      // Moving secondary flare halo tracking the primary wave crest along the arc
      const flareNormX = Math.sin(time * 0.48) * 0.36;
      const flareX = centerX + flareNormX * (archWidth * 0.5);
      const flareY = archPeakY + flareNormX * flareNormX * archHeight;
      const flareR = Math.max(180, width * 0.24);
      const flareGrad = ctx.createRadialGradient(flareX, flareY, 0, flareX, flareY, flareR);
      flareGrad.addColorStop(0.0, "rgba(210, 155, 255, 0.22)");
      flareGrad.addColorStop(0.45, "rgba(110, 48, 200, 0.10)");
      flareGrad.addColorStop(1.0, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = flareGrad;
      ctx.fillRect(Math.max(0, flareX - flareR), Math.max(0, flareY - flareR), flareR * 2, flareR * 2);

      // PredictiveArc fine pixel matrix constrained closely to the arc band for speed
      const sp = OPTIONS.spacing;
      const ds = OPTIONS.dotSize;
      const halfWidth = archWidth * 0.5;

      for (let x = 0; x < width; x += sp) {
        const normX = (x - centerX) / halfWidth;
        const absNormX = Math.abs(normX);
        const edgeFade = Math.max(0, 1 - Math.pow(absNormX, 2.5));
        if (edgeFade <= 0.02) continue;

        const curveY = archPeakY + normX * normX * archHeight;
        const thickness = (155 + (1 - absNormX) * 105) * OPTIONS.thickness;

        const yStart = Math.max(0, Math.floor((curveY - thickness) / sp) * sp);
        const yEnd = Math.min(height, curveY + thickness);
        if (yStart >= yEnd) continue;

        const waveX = Math.sin(x * 0.015 + time);

        for (let y = yStart; y < yEnd; y += sp) {
          const distanceToCurve = Math.abs(y - curveY);
          // Smoothly spread halo falloff so the outer corona tapers softly
          const linearFalloff = 1 - distanceToCurve / thickness;
          let intensity = linearFalloff * 0.65 + linearFalloff * linearFalloff * 0.35;
          const waveY = Math.cos(y * 0.02 + time);
          intensity = intensity * 0.72 + waveX * waveY * 0.28 * intensity;
          intensity *= edgeFade;
          if (intensity <= 0.018) continue;

          const clamped = Math.min(1, intensity);
          const lutIdx = Math.min(PALETTE_STEPS - 1, (clamped * (PALETTE_STEPS - 1)) | 0);
          ctx.fillStyle = palette[lutIdx];
          const sz = ds * clamped;
          ctx.fillRect(x, y, sz, sz);
        }
      }

      ctx.globalCompositeOperation = "source-over";
    }
    if (!reduceMotion) {
      raf = requestAnimationFrame(render);
    }
  };

  raf = requestAnimationFrame(render);

  return () => {
    if (raf) cancelAnimationFrame(raf);
    window.removeEventListener("resize", resize);
    const el = document.getElementById("solar-bg-canvas");
    if (el) el.remove();
  };
}
"""

_GLASS_DOCK_CSS = """
:host {
  display: block;
  width: 100%;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
.dock-shell {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 18px;
  border-radius: 22px;
  background: linear-gradient(135deg, rgba(20, 21, 27, 0.58), rgba(8, 9, 12, 0.70));
  border: 1px solid rgba(255, 255, 255, 0.14);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.15),
    0 10px 26px rgba(0, 0, 0, 0.50);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #f8fafc;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
}
.brand-badge {
  width: 32px;
  height: 32px;
  border-radius: 12px;
  display: grid;
  place-items: center;
  background: radial-gradient(circle at 30% 30%, #fb923c, #c2410c 72%, #7c2d12);
  box-shadow: 0 0 14px rgba(194, 65, 12, 0.45);
  color: #fff;
  font-weight: 700;
  font-size: 14px;
}
.brand-title {
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.01em;
}
.brand-sub {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 10px;
  color: rgba(248, 250, 252, 0.65);
  text-transform: uppercase;
  letter-spacing: 0.07em;
}
.dock-nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.dock-item {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 9px 16px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.13);
  background: rgba(255, 255, 255, 0.05);
  color: rgba(248, 250, 252, 0.86);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
}
.dock-item:hover {
  transform: translateY(-2px) scale(1.03);
  border-color: rgba(251, 146, 60, 0.65);
  color: #ffffff;
}
.dock-item[aria-pressed="true"] {
  background: linear-gradient(135deg, rgba(194, 65, 12, 0.48), rgba(234, 88, 12, 0.28));
  border-color: rgba(251, 146, 60, 0.85);
  color: #ffffff;
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.20),
    0 0 16px rgba(194, 65, 12, 0.40);
}
.dock-item svg {
  width: 15px;
  height: 15px;
  flex: none;
}
"""

_GLASS_DOCK_HTML = """
<div class="dock-shell">
  <div class="brand">
    <div class="brand-badge" aria-hidden="true">☀</div>
    <div>
      <div class="brand-title">1. Data input · Input source</div>
      <div class="brand-sub">SDO/HMI · ADITYA-L1 SUIT · AIA 1600 Å</div>
    </div>
  </div>
  <nav class="dock-nav" id="dock" aria-label="Input source selector">
    <button class="dock-item" data-source="Built-in Demo Sequence" type="button" aria-pressed="false">
      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <circle cx="8" cy="8" r="5.5"/><path d="M2.5 8c2.2-3 8.8-3 11 0"/>
      </svg>
      <span>Built-in Demo Sequence</span>
    </button>
    <button class="dock-item" data-source="Upload Paired FITS Cutouts" type="button" aria-pressed="false">
      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <rect x="2.2" y="2.2" width="11.6" height="11.6" rx="3"/><circle cx="8" cy="8" r="2.4"/>
      </svg>
      <span>Upload Paired FITS Cutouts</span>
    </button>
    <button class="dock-item" data-source="Upload Processed CSV" type="button" aria-pressed="false">
      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <path d="M3.5 2.5h5.5l3.5 3.5v7.5h-9z"/><path d="M9 2.5v3.5h3.5M5.5 9h5M5.5 11.2h3.5"/>
      </svg>
      <span>Upload Processed CSV</span>
    </button>
  </nav>
</div>
"""

_GLASS_DOCK_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const dock = parentElement.querySelector("#dock");
  if (!dock) return;
  const activeSource = (data && data.active) || "Built-in Demo Sequence";

  dock.querySelectorAll(".dock-item").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.dataset.source === activeSource));
    btn.onclick = () => {
      setStateValue("source", btn.dataset.source);
    };
  });
}
"""

_BG_COMPONENT = st.components.v2.component(
    "solar_bg_canvas",
    html=_BG_HTML,
    css=_BG_CSS,
    js=_BG_JS,
    isolate_styles=False,
)

_GLASS_DOCK_COMPONENT = st.components.v2.component(
    "solar_glass_dock",
    html=_GLASS_DOCK_HTML,
    css=_GLASS_DOCK_CSS,
    js=_GLASS_DOCK_JS,
)


def inject_halftone_and_glass_theme() -> None:
    """Mount global bottom PredictiveArc canvas and rounded liquid-glass CSS."""
    _BG_COMPONENT(key="solar_bg_canvas_mount")


def render_glass_input_dock(active_source: str, key: str = "solar_glass_dock") -> str:
    """Render the frosted liquid-glass top dock for selecting the input source."""
    result = _GLASS_DOCK_COMPONENT(
        data={"active": active_source},
        key=key,
        on_source_change=lambda: None,
    )
    chosen = getattr(result, "source", None)
    return str(chosen) if chosen else active_source
