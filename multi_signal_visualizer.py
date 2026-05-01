"""
multi_signal_visualizer.py
===========================
Enhanced visualization that shows multiple signals simultaneously:
- Original signal
- Generated signal (if applicable)
- Counterfactual signal (if applicable)
- Confidence gauge and prediction verdict
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle
import io
from PIL import Image

import config

# Color scheme
_DARK_BG   = "#0f1117"
_PANEL_BG  = "#1a1d27"
_ACCENT_F  = "#ef4444"   # fault red
_ACCENT_N  = "#22c55e"   # normal green
_ACCENT_B  = "#3b82f6"   # blue
_ACCENT_O  = "#f59e0b"   # orange (original)
_ACCENT_G  = "#a78bfa"   # purple (generated)
_ACCENT_C  = "#06b6d4"   # cyan (counterfactual)
_TEXT_MAIN = "#e2e8f0"
_TEXT_DIM  = "#64748b"
_GRID_CLR  = "#1e2535"
_FEAT_COLORS = ["#3b82f6", "#f59e0b", "#ec4899", "#22c55e"]
_FEAT_NAMES  = ["Voltage", "Current", "Noise", "Stability"]


def render_multi_signal_comparison(
    original_signal,
    generated_signal=None,
    counterfactual_signal=None,
    prediction=None,
    confidence=None,
    scenario_label="",
):
    """
    Create a comprehensive multi-signal visualization.
    
    Args:
        original_signal: np.ndarray (T, F) - Original/input signal
        generated_signal: np.ndarray (T, F) or None - Generated signal
        counterfactual_signal: np.ndarray (T, F) or None - Counterfactual signal
        prediction: int (0 or 1)
        confidence: float [0, 1]
        scenario_label: str - Label for the scenario (e.g., "Reduce Intensity")
        
    Returns:
        PIL.Image - Rendered plot
    """
    
    # Determine layout: how many signals to show?
    num_signals = 1
    if generated_signal is not None:
        num_signals += 1
    if counterfactual_signal is not None:
        num_signals += 1
    
    # Layout: left columns for signals, right column for gauge
    accent = _ACCENT_F if prediction == 1 else _ACCENT_N
    verdict_label = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"
    
    fig = plt.Figure(figsize=(16, 8), facecolor=_DARK_BG)
    
    # Use more flexible grid
    # Left side: signal plots (num_features rows × num_signals cols)
    # Right side: gauge (shares all rows)
    gs = gridspec.GridSpec(
        4, min(3, num_signals) + 1,
        figure=fig,
        hspace=0.50, wspace=0.40,
        left=0.05, right=0.96, top=0.88, bottom=0.08,
    )
    
    t = np.arange(config.WINDOW_SIZE)
    
    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL PLOTS (LEFT SECTION)
    # ─────────────────────────────────────────────────────────────────────────
    
    for feat_idx in range(4):  # 4 features
        row = feat_idx
        
        # Original signal
        ax_orig = fig.add_subplot(gs[row, 0])
        sig = original_signal[:, feat_idx]
        _plot_signal_axis(ax_orig, sig, t, _FEAT_NAMES[feat_idx], 
                         is_original=True, accent_color=_FEAT_COLORS[feat_idx])
        
        # Generated signal
        if generated_signal is not None and num_signals > 1:
            ax_gen = fig.add_subplot(gs[row, 1])
            sig_gen = generated_signal[:, feat_idx]
            _plot_signal_axis(ax_gen, sig_gen, t, f"{_FEAT_NAMES[feat_idx]}\n(Generated)", 
                             is_generated=True, accent_color=_ACCENT_G)
        
        # Counterfactual signal
        if counterfactual_signal is not None and num_signals > 2:
            ax_cf = fig.add_subplot(gs[row, 2])
            sig_cf = counterfactual_signal[:, feat_idx]
            _plot_signal_axis(ax_cf, sig_cf, t, f"{_FEAT_NAMES[feat_idx]}\n({scenario_label})", 
                             is_counterfactual=True, accent_color=_ACCENT_C)
    
    # ─────────────────────────────────────────────────────────────────────────
    # GAUGE & VERDICT (RIGHT SECTION)
    # ─────────────────────────────────────────────────────────────────────────
    
    ax_gauge = fig.add_subplot(gs[:, min(3, num_signals)])
    ax_gauge.set_facecolor(_PANEL_BG)
    ax_gauge.set_xlim(0, 1)
    ax_gauge.set_ylim(0, 1)
    ax_gauge.axis("off")
    
    # Background track
    track = FancyBboxPatch(
        (0.15, 0.12), 0.70, 0.50,
        boxstyle="round,pad=0.02",
        linewidth=0, facecolor=_DARK_BG
    )
    ax_gauge.add_patch(track)
    
    # Filled bar
    if confidence is not None:
        fill_h = 0.50 * confidence
        fill = FancyBboxPatch(
            (0.15, 0.12), 0.70, fill_h,
            boxstyle="round,pad=0.02",
            linewidth=0, facecolor=accent, alpha=0.85
        )
        ax_gauge.add_patch(fill)
        
        # Percentage text
        ax_gauge.text(
            0.50, 0.75, f"{confidence*100:.1f}%",
            ha="center", va="center", color=accent,
            fontsize=28, fontweight="bold",
            transform=ax_gauge.transAxes
        )
    
    ax_gauge.text(
        0.50, 0.65, "CONFIDENCE",
        ha="center", va="center", color=_TEXT_DIM,
        fontsize=10, transform=ax_gauge.transAxes
    )
    
    # Verdict label
    ax_gauge.text(
        0.50, 0.90, verdict_label,
        ha="center", va="center", color=accent,
        fontsize=13, fontweight="bold",
        transform=ax_gauge.transAxes
    )
    
    # Status icon
    status_icon = "●" if prediction == 1 else "✓"
    ax_gauge.text(
        0.50, 0.98, status_icon,
        ha="center", va="center", color=accent,
        fontsize=26, transform=ax_gauge.transAxes
    )
    
    # Scenario label
    if scenario_label:
        ax_gauge.text(
            0.50, 0.03,
            f"Scenario: {scenario_label}",
            ha="center", va="bottom", color=_ACCENT_C,
            fontsize=8, fontweight="bold",
            transform=ax_gauge.transAxes,
            style="italic"
        )
    
    ax_gauge.spines[:].set_color(_GRID_CLR)
    
    # ─────────────────────────────────────────────────────────────────────────
    # GLOBAL TITLE
    # ─────────────────────────────────────────────────────────────────────────
    
    title_extra = f" · {scenario_label}" if scenario_label else ""
    fig.suptitle(
        f"MULTI-SIGNAL ANALYSIS{title_extra}",
        color=_TEXT_MAIN, fontsize=14, fontweight="bold", y=0.96,
    )
    
    # ─────────────────────────────────────────────────────────────────────────
    # SAVE & RETURN
    # ─────────────────────────────────────────────────────────────────────────
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=_DARK_BG)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


def _plot_signal_axis(ax, signal, t, title, is_original=False, 
                      is_generated=False, is_counterfactual=False, accent_color=None):
    """
    Helper to plot a single signal axis with consistent styling.
    """
    ax.set_facecolor(_PANEL_BG)
    ax.spines[:].set_color(_GRID_CLR)
    ax.tick_params(colors=_TEXT_DIM, labelsize=8)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.grid(True, color=_GRID_CLR, linewidth=0.5, linestyle="--", alpha=0.5)
    
    # Determine line color
    if is_generated:
        line_color = _ACCENT_G
        alpha_fill = 0.10
    elif is_counterfactual:
        line_color = _ACCENT_C
        alpha_fill = 0.12
    else:
        line_color = accent_color if accent_color else _FEAT_COLORS[0]
        alpha_fill = 0.15
    
    # Plot signal
    ax.fill_between(t, signal, alpha=alpha_fill, color=line_color)
    ax.plot(t, signal, color=line_color, linewidth=2.0, zorder=3)
    
    # Running mean (smoothed)
    if config.WINDOW_SIZE >= 5:
        kernel = np.ones(5) / 5
        smoothed = np.convolve(signal, kernel, mode="same")
        ax.plot(t, smoothed, color="white", linewidth=0.7,
                linestyle="--", alpha=0.3, zorder=4)
    
    ax.set_xlim(0, config.WINDOW_SIZE - 1)
    ax.set_ylim(-0.05, 1.10)
    ax.set_title(title, color=_TEXT_MAIN, fontsize=10,
                 fontweight="bold", pad=6)
    ax.set_xlabel("Timestep", color=_TEXT_DIM, fontsize=7, labelpad=3)


def render_workflow_indicator(input_mode, has_generated, has_counterfactual):
    """
    Simple text-based workflow state indicator.
    
    Returns:
        str - Markdown-formatted workflow status
    """
    steps = []
    
    # Step 1: Input source
    if input_mode == "manual":
        steps.append("📊 Manual Input")
    elif input_mode == "generate_normal":
        steps.append("🟢 Generated Normal Signal")
    elif input_mode == "generate_fault":
        steps.append("🔴 Generated Fault Signal")
    
    # Step 2: Generation status
    if has_generated:
        steps.append("✓ Signal Ready")
    
    # Step 3: Counterfactual application
    if has_counterfactual:
        steps.append("🔄 Counterfactual Applied")
    
    # Step 4: Analysis complete
    steps.append("📈 Analysis Complete")
    
    workflow = " → ".join(steps)
    return f"**Workflow:** {workflow}"
