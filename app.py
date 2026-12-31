"""Gradio web interface for the Colour Blindness Simulator.

Contains UI layout, styling, and formatting only; all mathematical
calculations live in transforms.py.
"""

from __future__ import annotations

import os
import tempfile
from typing import Optional, Tuple

import gradio as gr
from PIL import Image

from transforms import (
    DEFICIENCY_DESCRIPTIONS,
    DEFICIENCY_TYPES,
    MAX_IMAGE_SIZE,
    analyze_transform,
    compute_confusion_pair,
    create_sample_image,
    simulate_image,
)

# Keep temporary download files isolated in one directory.
_TEMP_DIR = tempfile.mkdtemp(prefix="cb_sim_")

# Visual metadata for cone badges and accents (UI-only).
_CONE_META = {
    "Protanopia": {
        "missing": "L",
        "accent": "#e11d48",
        "soft": "rgba(225, 29, 72, 0.12)",
        "tag": "Missing L-Cone (Long / Red)",
    },
    "Deuteranopia": {
        "missing": "M",
        "accent": "#059669",
        "soft": "rgba(5, 150, 105, 0.12)",
        "tag": "Missing M-Cone (Medium / Green)",
    },
    "Tritanopia": {
        "missing": "S",
        "accent": "#2563eb",
        "soft": "rgba(37, 99, 235, 0.12)",
        "tag": "Missing S-Cone (Short / Blue)",
    },
}


def _format_number(value: float) -> str:
    """Format a scalar cleanly for matrix and vector display."""
    if abs(value) < 1e-12:
        return "0.0000"
    return f"{value: .4f}".strip()


def _format_matrix_html(matrix, title: str, row_labels: Optional[list[str]] = None) -> str:
    """Render a 2D numeric array with styled mathematical square brackets."""
    labels_html = ""
    if row_labels:
        labels_html = (
            "<div class='mat-row-labels'>"
            + "".join(f"<span>{lbl}</span>" for lbl in row_labels)
            + "</div>"
        )

    rows_html = []
    for row in matrix:
        cells = "".join(f"<td>{_format_number(float(val))}</td>" for val in row)
        rows_html.append(f"<tr>{cells}</tr>")

    return (
        f"<div class='mat-section'>"
        f"<div class='card-kicker'>{title}</div>"
        f"<div class='mat-wrap'>"
        f"{labels_html}"
        f"<div class='mat-bracket'>"
        f"<table class='mat-grid'><tbody>{''.join(rows_html)}</tbody></table>"
        f"</div>"
        f"</div>"
        f"</div>"
    )


def _format_vector_html(vec, label: str, sublabel: str = "") -> str:
    """Render a column vector inside mathematical square brackets."""
    rows = "".join(f"<tr><td>{_format_number(float(v))}</td></tr>" for v in vec)
    sub_html = f"<span class='vec-sub'>{sublabel}</span>" if sublabel else ""
    return (
        f"<div class='vec-card'>"
        f"<div class='vec-label'>{label}{sub_html}</div>"
        f"<div class='mat-bracket'>"
        f"<table class='mat-grid vec-grid'><tbody>{rows}</tbody></table>"
        f"</div>"
        f"</div>"
    )


def _render_cone_pills(deficiency_type: str) -> str:
    """Render L/M/S cone status pills highlighting the dropped cone."""
    missing = _CONE_META[deficiency_type]["missing"]
    cones = [("L", "Red"), ("M", "Green"), ("S", "Blue")]
    pills = []
    for code, colour_name in cones:
        if code == missing:
            pills.append(
                f"<span class='cone-pill cone-off' title='{colour_name} cone dropped'>"
                f"<strong>{code}</strong> {colour_name} &times;"
                f"</span>"
            )
        else:
            pills.append(
                f"<span class='cone-pill cone-on' title='{colour_name} cone active'>"
                f"<strong>{code}</strong> {colour_name} &#10003;"
                f"</span>"
            )
    return f"<div class='cone-row'>{''.join(pills)}</div>"


def _render_singular_bars(singular_values) -> str:
    """Render normalized horizontal bars illustrating singular value collapse."""
    s_vals = [float(s) for s in singular_values]
    max_s = max(s_vals) if s_vals and max(s_vals) > 0 else 1.0
    rows = []
    for idx, val in enumerate(s_vals, start=1):
        pct = max(0.0, min(100.0, (val / max_s) * 100.0))
        is_zero = val < 1e-10
        bar_cls = "sv-fill sv-zero" if is_zero else "sv-fill"
        val_txt = f"{val:.2e}" if val < 1e-3 else f"{val:.4f}"
        tag_html = "<span class='sv-chip'>collapsed</span>" if is_zero else ""
        rows.append(
            f"<div class='sv-row'>"
            f"<span class='sv-name'>&sigma;<sub>{idx}</sub></span>"
            f"<div class='sv-track'><div class='{bar_cls}' style='width:{max(pct, 1.5 if is_zero else 4):.1f}%;'></div></div>"
            f"<span class='sv-val'>{val_txt}</span>"
            f"{tag_html}"
            f"</div>"
        )
    return (
        "<div class='sv-box'>"
        "<div class='sv-title'>Singular Values (SVD)</div>"
        f"{''.join(rows)}"
        "</div>"
    )


def _render_null_weights(null_vec) -> str:
    """Render simple signed bars showing R, G, B weights of the null vector."""
    channels = [("R", "#ef4444"), ("G", "#22c55e"), ("B", "#3b82f6")]
    max_abs = max(abs(float(v)) for v in null_vec) or 1.0
    rows = []
    for (name, color), raw in zip(channels, null_vec):
        val = float(raw)
        pct = (abs(val) / max_abs) * 50.0
        left = 50.0 if val >= 0 else 50.0 - pct
        rows.append(
            f"<div class='nw-row'>"
            f"<span class='nw-label'>{name}</span>"
            f"<div class='nw-track'>"
            f"<div class='nw-mid'></div>"
            f"<div class='nw-bar' style='left:{left:.1f}%;width:{pct:.1f}%;background:{color};'></div>"
            f"</div>"
            f"<span class='nw-val'>{_format_number(val)}</span>"
            f"</div>"
        )
    return (
        "<div class='nw-box'>"
        "<div class='sv-title'>Direction Lost in RGB (n<sub>1</sub>)</div>"
        f"{''.join(rows)}"
        "</div>"
    )


def _swatch_card(title: str, hex_color: str, linear_vec, srgb_255) -> str:
    """Render a large rounded colour swatch card with hex, sRGB, and linear data."""
    lin_str = ", ".join(f"{float(v):.3f}" for v in linear_vec)
    rgb_str = f"({srgb_255[0]}, {srgb_255[1]}, {srgb_255[2]})"
    return (
        f"<div class='swatch-card'>"
        f"<div class='swatch-preview' style='background:{hex_color};'>"
        f"<span class='hex-chip'>{hex_color}</span>"
        f"</div>"
        f"<div class='swatch-info'>"
        f"<div class='swatch-name'>{title}</div>"
        f"<div class='swatch-line'><span>sRGB</span><code>{rgb_str}</code></div>"
        f"<div class='swatch-line'><span>Linear</span><code>[{lin_str}]</code></div>"
        f"</div>"
        f"</div>"
    )


def _cone_banner_html(deficiency_type: str) -> str:
    """Render a compact info banner for the currently selected deficiency type."""
    meta = _CONE_META[deficiency_type]
    desc = DEFICIENCY_DESCRIPTIONS[deficiency_type]
    return (
        f"<div class='cone-banner' style='--accent:{meta['accent']};--accent-soft:{meta['soft']};'>"
        f"<div class='cone-banner-title'>{meta['tag']}</div>"
        f"<div class='cone-banner-desc'>{desc}</div>"
        f"</div>"
    )


def build_linear_algebra_html(deficiency_type: str) -> str:
    """Build the styled Linear Algebra analysis panel."""
    info = analyze_transform(deficiency_type)
    pair = compute_confusion_pair(deficiency_type)
    meta = _CONE_META[deficiency_type]

    matrix = info["matrix"]
    null_basis = info["null_basis"]
    range_basis = info["range_basis"]
    singular_values = info["singular_values"]
    rank = info["rank"]
    nullity = info["nullity"]
    tol = info["tolerance"]
    holds = info["rank_nullity_holds"]
    null_residual = info["null_residual"]
    idemp_error = info["idempotence_error"]
    null_vec = info["null_vector"]

    range_cols = "".join(
        _format_vector_html(range_basis[:, col], f"u<sub>{col + 1}</sub>", "unit")
        for col in range(range_basis.shape[1])
    )
    null_cols = "".join(
        _format_vector_html(null_basis[:, col], f"n<sub>{col + 1}</sub>", "unit")
        for col in range(null_basis.shape[1])
    )

    verify_label = f"Verified: {rank} + {nullity} = 3" if holds else "Check failed"
    verify_cls = "pill-ok" if holds else "pill-err"

    t_val = pair["t"]
    orig_diff = pair["original_diff"]
    sim_diff_raw = pair["simulated_diff_raw"]
    sim_diff_clip = pair["simulated_diff_clipped"]

    return f"""
<div class="la-shell" style="--accent:{meta['accent']};--accent-soft:{meta['soft']};">
  <div class="la-top-bar">
    <div>
      <div class="la-eyebrow">SVD &amp; RANK-NULLITY ANALYSIS</div>
      <h3 class="la-title">{deficiency_type} Transformation</h3>
      <p class="la-subtitle">Computed via <code>np.linalg.svd</code> with tolerance <code>{tol:.0e}</code>.</p>
    </div>
    {_render_cone_pills(deficiency_type)}
  </div>

  <div class="la-two-col">
    <div class="ui-card">
      {_format_matrix_html(matrix, "Transformation Matrix T = A<sup>&minus;1</sup> P A", ["R", "G", "B"])}
      <p class="card-caption">This 3&times;3 matrix maps each linear RGB colour directly into the simulated {deficiency_type.lower()} colour.</p>
      {_render_singular_bars(singular_values)}
    </div>

    <div class="ui-card">
      <div class="card-kicker">Rank-Nullity Theorem</div>
      <div class="rn-equation">
        <div class="rn-tile">
          <div class="rn-num">{rank}</div>
          <div class="rn-lbl">Rank</div>
        </div>
        <div class="rn-sign">+</div>
        <div class="rn-tile rn-tile-accent">
          <div class="rn-num">{nullity}</div>
          <div class="rn-lbl">Nullity</div>
        </div>
        <div class="rn-sign">=</div>
        <div class="rn-tile">
          <div class="rn-num">{rank + nullity}</div>
          <div class="rn-lbl">Dim(RGB)</div>
        </div>
      </div>
      <div class="pill-row">
        <span class="status-pill {verify_cls}">&#10003; {verify_label}</span>
        <span class="metric-chip"><code>||T n|| = {null_residual:.2e}</code></span>
        <span class="metric-chip"><code>||T&sup2; &minus; T|| = {idemp_error:.2e}</code></span>
      </div>
      <div class="explain-stack">
        <div class="explain-item"><strong>Rank = {rank}:</strong> All simulated colours flatten onto a 2D plane instead of filling the full 3D RGB cube.</div>
        <div class="explain-item"><strong>Nullity = {nullity}:</strong> Exactly one direction of colour information is completely lost and mapped to zero.</div>
        <div class="explain-item"><strong>Theorem Check:</strong> Dimensions kept ({rank}) plus dimensions lost ({nullity}) equal the 3 input RGB channels.</div>
      </div>
    </div>
  </div>

  <div class="la-two-col">
    <div class="ui-card">
      <div class="card-kicker">Range Basis (Column Space of T)</div>
      <div class="basis-flex">{range_cols}</div>
      <p class="card-caption">These two orthonormal vectors span the 2D plane of all colours that remain distinguishable after applying <code>T</code>.</p>
    </div>

    <div class="ui-card">
      <div class="card-kicker">Null Space Basis (Kernel of T)</div>
      <div class="null-layout">
        {null_cols}
        {_render_null_weights(null_vec)}
      </div>
      <p class="card-caption">Adding any multiple of <code>n<sub>1</sub></code> changes the true colour without changing the simulated output.</p>
    </div>
  </div>

  <div class="ui-card confusion-panel">
    <div class="confusion-header">
      <div>
        <div class="card-kicker">Confusion Pair Demonstration</div>
        <div class="confusion-sub">Starting from linear mid-grey <code>c = [0.5, 0.5, 0.5]</code> with step <code>t = {t_val:.4f}</code> so every channel stays in <code>[0, 1]</code>.</div>
      </div>
      <span class="metric-chip"><code>T(c + t&middot;n) = T(c) + t(T n) = T(c)</code></span>
    </div>

    <div class="confusion-grid">
      <div class="confusion-side">
        <div class="side-header">
          <span>Before <code>T</code> &mdash; Original Colours</span>
          <span class="side-badge badge-apart">Different</span>
        </div>
        <div class="swatch-pair">
          {_swatch_card("c (mid-grey)", pair["c_hex"], pair["c"], pair["c_srgb_255"])}
          {_swatch_card("c + t&middot;n", pair["c_plus_tn_hex"], pair["c_plus_tn"], pair["c_plus_tn_srgb_255"])}
        </div>
        <div class="diff-footer diff-apart">Linear distance <code>||(c + t&middot;n) &minus; c|| = {orig_diff:.4f}</code> &mdash; clearly distinct.</div>
      </div>

      <div class="confusion-arrow" aria-hidden="true">
        <div class="arrow-pill">Apply T</div>
        <div class="arrow-glyph">&rarr;</div>
      </div>

      <div class="confusion-side">
        <div class="side-header">
          <span>After <code>T</code> &mdash; Simulated Output</span>
          <span class="side-badge badge-match">Identical Match</span>
        </div>
        <div class="swatch-pair">
          {_swatch_card("T c", pair["c_sim_hex"], pair["c_sim"], pair["c_sim_srgb_255"])}
          {_swatch_card("T (c + t&middot;n)", pair["c_plus_tn_sim_hex"], pair["c_plus_tn_sim"], pair["c_plus_tn_sim_srgb_255"])}
        </div>
        <div class="diff-footer diff-match">Linear distance <code>||T(c + t&middot;n) &minus; T c|| = {sim_diff_raw:.2e}</code> (clipped: <code>{sim_diff_clip:.2e}</code>).</div>
      </div>
    </div>
  </div>
</div>
"""


def _save_download_file(image: Optional[Image.Image], deficiency_type: str) -> Optional[str]:
    """Save the simulated image as a lossless PNG file for the download button."""
    if image is None:
        return None
    filename = f"simulated_{deficiency_type.lower()}.png"
    output_path = os.path.join(_TEMP_DIR, filename)
    image.save(output_path, format="PNG")
    return output_path


def run_simulation(
    image: Optional[Image.Image],
    deficiency_type: str,
) -> Tuple[Optional[Image.Image], object, Optional[str], str, str, str]:
    """Run simulation and refresh comparison images, download file, status, and analysis."""
    panel_html = build_linear_algebra_html(deficiency_type)
    banner_html = _cone_banner_html(deficiency_type)

    if image is None:
        status = (
            "<div class='sim-status sim-status-idle'>"
            "No image uploaded yet. Drop an image on the left or click <strong>Load Sample</strong>, then press <strong>Simulate</strong>."
            "</div>"
        )
        return None, gr.update(value=None, label=f"Simulated Image — {deficiency_type}"), None, status, banner_html, panel_html

    orig_out, sim_out = simulate_image(image, deficiency_type)
    download_path = _save_download_file(sim_out, deficiency_type)

    orig_w, orig_h = image.size
    out_w, out_h = orig_out.size  # type: ignore[union-attr]
    resized_note = ""
    if (orig_w, orig_h) != (out_w, out_h):
        resized_note = f" &middot; Resized from {orig_w}&times;{orig_h} to {out_w}&times;{out_h} px (max {MAX_IMAGE_SIZE} px)"

    status = (
        f"<div class='sim-status sim-status-ok'>"
        f"&#10003; Simulated <strong>{deficiency_type}</strong> &middot; {out_w}&times;{out_h} px &middot; mode <code>{orig_out.mode}</code>{resized_note}"  # type: ignore[union-attr]
        f"</div>"
    )
    return (
        orig_out,
        gr.update(value=sim_out, label=f"Simulated Image — {deficiency_type}"),
        download_path,
        status,
        banner_html,
        panel_html,
    )


def load_sample_and_simulate(
    deficiency_type: str,
) -> Tuple[Image.Image, Optional[Image.Image], object, Optional[str], str, str, str]:
    """Load the built-in colour test card and immediately simulate it."""
    sample = create_sample_image()
    orig_out, sim_update, download_path, status, banner_html, panel_html = run_simulation(
        sample, deficiency_type
    )
    return sample, orig_out, sim_update, download_path, status, banner_html, panel_html


def update_for_type(
    image: Optional[Image.Image],
    deficiency_type: str,
) -> Tuple[Optional[Image.Image], object, Optional[str], str, str, str]:
    """Refresh banner, linear algebra panel, and re-simulate any loaded image immediately."""
    return run_simulation(image, deficiency_type)


CUSTOM_CSS = """
.gradio-container {
    max-width: 1220px !important;
    margin: 0 auto !important;
    padding: 0.75rem 1.25rem 2rem !important;
}

/* ---------- Hero Header ---------- */
.hero-wrap {
    text-align: center;
    padding: 2rem 1.5rem 1.5rem;
    margin-bottom: 1.25rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.10) 0%, rgba(13, 148, 136, 0.08) 55%, rgba(236, 72, 153, 0.06) 100%);
    border: 1px solid rgba(99, 102, 241, 0.22);
    box-shadow: 0 10px 30px -18px rgba(15, 23, 42, 0.28);
}
.hero-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    background: rgba(79, 70, 229, 0.13);
    color: #4f46e5;
    border: 1px solid rgba(79, 70, 229, 0.25);
    margin-bottom: 0.75rem;
}
.dark .hero-pill {
    color: #a5b4fc;
    background: rgba(99, 102, 241, 0.22);
}
.hero-title {
    margin: 0 0 0.45rem;
    font-size: clamp(1.9rem, 3.6vw, 2.75rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.15;
    background: linear-gradient(90deg, #4338ca, #0f766e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.dark .hero-title {
    background: linear-gradient(90deg, #a5b4fc, #5eead4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    margin: 0 auto 1.1rem;
    max-width: 660px;
    font-size: 1rem;
    opacity: 0.84;
    line-height: 1.5;
}
.pipeline-strip {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 0.4rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.76rem;
}
.pipe-step {
    padding: 0.28rem 0.65rem;
    border-radius: 8px;
    background: var(--block-background-fill, #ffffff);
    border: 1px solid rgba(128, 128, 128, 0.24);
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}
.pipe-step-accent {
    border-color: rgba(79, 70, 229, 0.45);
    background: rgba(79, 70, 229, 0.10);
    color: #4338ca;
}
.dark .pipe-step-accent {
    color: #c7d2fe;
}
.pipe-arrow {
    opacity: 0.5;
    font-weight: 700;
}

/* ---------- Section Headings ---------- */
.section-head {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 1.15rem 0 0.5rem;
}
.section-num {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #4f46e5, #0d9488);
    color: #ffffff;
    flex-shrink: 0;
}
.section-title {
    margin: 0;
    font-size: 1.12rem;
    font-weight: 700;
}
.section-note {
    margin-left: auto;
    font-size: 0.82rem;
    opacity: 0.68;
}

/* ---------- Controls ---------- */
.control-card {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 14px;
    padding: 1rem !important;
    background: var(--block-background-fill, #ffffff);
    box-shadow: 0 4px 16px -12px rgba(15, 23, 42, 0.2);
}
.cone-banner {
    border-left: 4px solid var(--accent);
    background: var(--accent-soft);
    border-radius: 8px;
    padding: 0.6rem 0.8rem;
    margin: 0.15rem 0 0.35rem;
}
.cone-banner-title {
    font-weight: 700;
    font-size: 0.86rem;
    color: var(--accent);
}
.cone-banner-desc {
    font-size: 0.82rem;
    opacity: 0.88;
    margin-top: 0.12rem;
}
.sim-status {
    font-size: 0.82rem;
    padding: 0.55rem 0.75rem;
    border-radius: 9px;
    line-height: 1.4;
    border: 1px solid transparent;
}
.sim-status-idle {
    background: rgba(128, 128, 128, 0.08);
    border-color: rgba(128, 128, 128, 0.20);
}
.sim-status-ok {
    background: rgba(16, 185, 129, 0.11);
    border-color: rgba(16, 185, 129, 0.30);
    color: #047857;
}
.dark .sim-status-ok {
    color: #6ee7b7;
}
.btn-primary-sim button, button.btn-primary-sim {
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 6px 16px -8px rgba(79, 70, 229, 0.65) !important;
}

/* ---------- Image Frames ---------- */
.img-frame {
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: 0 6px 22px -14px rgba(15, 23, 42, 0.32) !important;
}

/* ---------- Linear Algebra Shell ---------- */
.la-shell {
    border: 1px solid rgba(128, 128, 128, 0.24);
    border-top: 4px solid var(--accent);
    border-radius: 16px;
    padding: 1.35rem;
    background: linear-gradient(180deg, var(--accent-soft) 0%, rgba(128, 128, 128, 0.025) 140px);
    box-shadow: 0 12px 32px -22px rgba(15, 23, 42, 0.35);
}
.la-top-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.9rem;
    margin-bottom: 1.15rem;
}
.la-eyebrow {
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.09em;
    color: var(--accent);
    margin-bottom: 0.2rem;
}
.la-title {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 800;
}
.la-subtitle {
    margin: 0.2rem 0 0;
    font-size: 0.88rem;
    opacity: 0.8;
}
.cone-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.cone-pill {
    font-size: 0.78rem;
    padding: 0.32rem 0.7rem;
    border-radius: 999px;
    font-weight: 600;
    border: 1px solid transparent;
}
.cone-on {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.32);
    color: #047857;
}
.dark .cone-on {
    color: #6ee7b7;
}
.cone-off {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
    text-decoration: line-through;
    text-decoration-thickness: 1.5px;
}

.la-two-col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
}
.ui-card {
    border: 1px solid rgba(128, 128, 128, 0.20);
    border-radius: 13px;
    padding: 1.1rem;
    background: var(--block-background-fill, #ffffff);
    box-shadow: 0 3px 12px -8px rgba(15, 23, 42, 0.18);
}
.card-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.72;
    margin-bottom: 0.7rem;
}
.card-caption {
    margin: 0.7rem 0 0;
    font-size: 0.86rem;
    line-height: 1.48;
    opacity: 0.88;
}

/* ---------- Mathematical Bracketed Matrices ---------- */
.mat-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.mat-row-labels {
    display: flex;
    flex-direction: column;
    justify-content: space-around;
    height: 100%;
    font-size: 0.74rem;
    font-weight: 700;
    opacity: 0.58;
    gap: 0.65rem;
    padding: 0.3rem 0;
}
.mat-bracket {
    position: relative;
    padding: 0.3rem 0.55rem;
    border-left: 2.5px solid currentColor;
    border-right: 2.5px solid currentColor;
    border-radius: 6px;
}
.mat-grid {
    border-collapse: collapse;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9rem;
    font-weight: 600;
}
.mat-grid td {
    padding: 0.32rem 0.7rem;
    text-align: right;
    min-width: 72px;
}
.vec-grid td {
    min-width: 78px;
}
.basis-flex {
    display: flex;
    flex-wrap: wrap;
    gap: 1.15rem;
    align-items: flex-start;
}
.vec-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.35rem;
}
.vec-label {
    font-size: 0.88rem;
    font-weight: 700;
}
.vec-sub {
    font-size: 0.68rem;
    font-weight: 600;
    margin-left: 0.35rem;
    padding: 0.1rem 0.35rem;
    border-radius: 5px;
    background: rgba(128, 128, 128, 0.14);
    opacity: 0.82;
}

/* ---------- Singular Value Bars ---------- */
.sv-box {
    margin-top: 0.95rem;
    padding-top: 0.8rem;
    border-top: 1px dashed rgba(128, 128, 128, 0.28);
}
.sv-title {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.68;
    margin-bottom: 0.45rem;
}
.sv-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.35rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.8rem;
}
.sv-name {
    width: 24px;
    font-weight: 700;
}
.sv-track {
    flex: 1;
    height: 9px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.16);
    overflow: hidden;
}
.sv-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4f46e5, #0d9488);
}
.sv-zero {
    background: var(--accent);
}
.sv-val {
    width: 72px;
    text-align: right;
    font-weight: 600;
}
.sv-chip {
    font-family: inherit;
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    padding: 0.12rem 0.42rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
}

/* ---------- Rank-Nullity Equation ---------- */
.rn-equation {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    margin: 0.35rem 0 0.85rem;
}
.rn-tile {
    flex: 1;
    max-width: 112px;
    text-align: center;
    padding: 0.65rem 0.5rem;
    border-radius: 11px;
    border: 1px solid rgba(128, 128, 128, 0.24);
    background: rgba(128, 128, 128, 0.05);
}
.rn-tile-accent {
    border-color: var(--accent);
    background: var(--accent-soft);
}
.rn-num {
    font-size: 1.85rem;
    font-weight: 800;
    line-height: 1.1;
}
.rn-lbl {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.72;
    margin-top: 0.15rem;
}
.rn-sign {
    font-size: 1.45rem;
    font-weight: 700;
    opacity: 0.55;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.85rem;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    font-size: 0.77rem;
    font-weight: 700;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
}
.pill-ok {
    background: rgba(16, 185, 129, 0.14);
    color: #047857;
}
.dark .pill-ok {
    color: #6ee7b7;
}
.pill-err {
    background: rgba(239, 68, 68, 0.14);
    color: #b91c1c;
}
.metric-chip {
    display: inline-flex;
    align-items: center;
    font-size: 0.74rem;
    padding: 0.22rem 0.55rem;
    border-radius: 8px;
    background: rgba(128, 128, 128, 0.10);
    border: 1px solid rgba(128, 128, 128, 0.18);
}
.explain-stack {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}
.explain-item {
    font-size: 0.85rem;
    line-height: 1.42;
    padding: 0.42rem 0.7rem;
    border-left: 3px solid rgba(79, 70, 229, 0.45);
    background: rgba(79, 70, 229, 0.045);
    border-radius: 0 7px 7px 0;
}

/* ---------- Null Space Diverging Bars ---------- */
.null-layout {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 1.25rem;
}
.nw-box {
    flex: 1;
    min-width: 195px;
}
.nw-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.42rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.8rem;
}
.nw-label {
    width: 16px;
    font-weight: 800;
}
.nw-track {
    position: relative;
    flex: 1;
    height: 10px;
    border-radius: 999px;
    background: rgba(128, 128, 128, 0.15);
    overflow: hidden;
}
.nw-mid {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: rgba(128, 128, 128, 0.55);
}
.nw-bar {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 999px;
}
.nw-val {
    width: 62px;
    text-align: right;
    font-weight: 600;
}

/* ---------- Confusion Pair Panel ---------- */
.confusion-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.65rem;
    margin-bottom: 0.9rem;
}
.confusion-header .card-kicker {
    margin-bottom: 0.25rem;
}
.confusion-sub {
    font-size: 0.87rem;
    opacity: 0.84;
}
.confusion-grid {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 0.9rem;
    align-items: center;
}
@media (max-width: 820px) {
    .confusion-grid {
        grid-template-columns: 1fr;
    }
    .confusion-arrow {
        transform: rotate(90deg);
        margin: 0.15rem auto;
    }
}
.confusion-side {
    border: 1px solid rgba(128, 128, 128, 0.20);
    border-radius: 12px;
    padding: 0.85rem;
    background: rgba(128, 128, 128, 0.03);
}
.side-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.84rem;
    font-weight: 700;
    margin-bottom: 0.65rem;
}
.side-badge {
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
}
.badge-apart {
    background: rgba(245, 158, 11, 0.15);
    color: #b45309;
}
.dark .badge-apart {
    color: #fcd34d;
}
.badge-match {
    background: rgba(16, 185, 129, 0.15);
    color: #047857;
}
.dark .badge-match {
    color: #6ee7b7;
}
.confusion-arrow {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.1rem;
    padding: 0 0.2rem;
}
.arrow-pill {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.68;
}
.arrow-glyph {
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--accent);
    line-height: 1;
}
.swatch-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.7rem;
}
.swatch-card {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 10px;
    overflow: hidden;
    background: var(--block-background-fill, #ffffff);
    box-shadow: 0 3px 10px -6px rgba(15, 23, 42, 0.25);
}
.swatch-preview {
    position: relative;
    height: 104px;
    width: 100%;
    border-bottom: 1px solid rgba(128, 128, 128, 0.18);
}
.hex-chip {
    position: absolute;
    right: 8px;
    bottom: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.16rem 0.45rem;
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.72);
    color: #ffffff;
    backdrop-filter: blur(4px);
}
.swatch-info {
    padding: 0.55rem 0.65rem;
    font-size: 0.76rem;
}
.swatch-name {
    font-weight: 700;
    font-size: 0.82rem;
    margin-bottom: 0.2rem;
}
.swatch-line {
    display: flex;
    justify-content: space-between;
    gap: 0.4rem;
    opacity: 0.82;
    margin-top: 0.12rem;
}
.diff-footer {
    margin-top: 0.6rem;
    font-size: 0.79rem;
    font-weight: 600;
}
.diff-apart {
    color: #b45309;
}
.dark .diff-apart {
    color: #fcd34d;
}
.diff-match {
    color: #047857;
}
.dark .diff-match {
    color: #6ee7b7;
}

/* ---------- Footer ---------- */
.app-footer {
    margin-top: 1.5rem;
    padding: 0.85rem 1rem;
    text-align: center;
    font-size: 0.8rem;
    opacity: 0.72;
    border-top: 1px solid rgba(128, 128, 128, 0.2);
}
"""


def build_app() -> gr.Blocks:
    """Create and configure the styled Gradio Blocks application."""
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="teal",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_lg,
    )

    with gr.Blocks(title="Colour Blindness Simulator", theme=theme, css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div class="hero-wrap">
              <div class="hero-pill">Linear Algebra Project &middot; SVD &amp; Rank-Nullity Theorem</div>
              <h1 class="hero-title">Colour Blindness Simulator</h1>
              <p class="hero-subtitle">
                Upload any image to see how linear projections in LMS cone space collapse a 3D colour world
                onto a 2D plane&mdash;and inspect the exact matrix, bases, and confusion pairs live.
              </p>
              <div class="pipeline-strip">
                <span class="pipe-step">sRGB</span>
                <span class="pipe-arrow">&rarr;</span>
                <span class="pipe-step">Linear RGB</span>
                <span class="pipe-arrow">&rarr;</span>
                <span class="pipe-step">LMS (A)</span>
                <span class="pipe-arrow">&rarr;</span>
                <span class="pipe-step pipe-step-accent">Projection (P)</span>
                <span class="pipe-arrow">&rarr;</span>
                <span class="pipe-step">Linear RGB (A<sup>&minus;1</sup>)</span>
                <span class="pipe-arrow">&rarr;</span>
                <span class="pipe-step">sRGB</span>
              </div>
            </div>
            """
        )

        gr.HTML(
            """
            <div class="section-head">
              <span class="section-num">1</span>
              <h2 class="section-title">Upload &amp; Configure</h2>
              <span class="section-note">Supports PNG, JPG, WebP, grayscale &amp; transparent PNGs (auto-resized &le; 1600 px)</span>
            </div>
            """
        )

        with gr.Row(equal_height=True):
            image_input = gr.Image(
                type="pil",
                image_mode=None,
                height=310,
                label="Upload Image",
                sources=["upload", "clipboard"],
                elem_classes=["img-frame"],
                scale=7,
            )
            with gr.Column(scale=5, elem_classes=["control-card"]):
                type_dropdown = gr.Dropdown(
                    choices=DEFICIENCY_TYPES,
                    value=DEFICIENCY_TYPES[0],
                    label="Colour Vision Deficiency Type",
                )
                cone_banner = gr.HTML(value=_cone_banner_html(DEFICIENCY_TYPES[0]))
                simulate_btn = gr.Button(
                    "Simulate Transformation",
                    variant="primary",
                    size="lg",
                    elem_classes=["btn-primary-sim"],
                )
                with gr.Row():
                    sample_btn = gr.Button("Load Sample Image", variant="secondary")
                    download_btn = gr.DownloadButton(
                        label="Download PNG",
                        value=None,
                        variant="secondary",
                    )
                status_html = gr.HTML(
                    value=(
                        "<div class='sim-status sim-status-idle'>"
                        "Upload an image or click <strong>Load Sample Image</strong> to test all three types right away."
                        "</div>"
                    )
                )

        gr.HTML(
            """
            <div class="section-head">
              <span class="section-num">2</span>
              <h2 class="section-title">Side-by-Side Comparison</h2>
              <span class="section-note">Hover an image for fullscreen or quick download</span>
            </div>
            """
        )

        with gr.Row():
            original_output = gr.Image(
                type="pil",
                image_mode=None,
                format="png",
                height=400,
                label="Original Image",
                show_download_button=True,
                interactive=False,
                elem_classes=["img-frame"],
            )
            simulated_output = gr.Image(
                type="pil",
                image_mode=None,
                format="png",
                height=400,
                label="Simulated Image",
                show_download_button=True,
                interactive=False,
                elem_classes=["img-frame"],
            )

        gr.HTML(
            """
            <div class="section-head">
              <span class="section-num">3</span>
              <h2 class="section-title">Linear Algebra Breakdown</h2>
              <span class="section-note">Updates automatically when you change the type</span>
            </div>
            """
        )

        la_panel = gr.HTML(value=build_linear_algebra_html(DEFICIENCY_TYPES[0]))

        gr.HTML(
            """
            <div class="app-footer">
              <strong>Educational Approximation</strong> &middot;
              Matrix projections approximate human vision (especially for tritanopia), clipping to <code>[0, 1]</code> is non-linear,
              and this tool is <strong>not</strong> intended for medical diagnosis.
            </div>
            """
        )

        simulate_btn.click(
            fn=run_simulation,
            inputs=[image_input, type_dropdown],
            outputs=[
                original_output,
                simulated_output,
                download_btn,
                status_html,
                cone_banner,
                la_panel,
            ],
        )
        sample_btn.click(
            fn=load_sample_and_simulate,
            inputs=[type_dropdown],
            outputs=[
                image_input,
                original_output,
                simulated_output,
                download_btn,
                status_html,
                cone_banner,
                la_panel,
            ],
        )
        type_dropdown.change(
            fn=update_for_type,
            inputs=[image_input, type_dropdown],
            outputs=[
                original_output,
                simulated_output,
                download_btn,
                status_html,
                cone_banner,
                la_panel,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    port = int(os.environ.get("PORT", "7860"))
    server_name = os.environ.get("SERVER_NAME", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.launch(server_name=server_name, server_port=port)
