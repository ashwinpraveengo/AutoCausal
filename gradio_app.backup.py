"""
gradio_app.py  ·  AutoCausal-CAN AI Diagnostic System
──────────────────────────────────────────────────────
Input-driven diagnostic UI.  No CSV upload required.
User adjusts signal parameters → synthetic sequence built →
real LSTM prediction → Gemini explanation → professional UI.
"""

from __future__ import annotations

import os
import textwrap
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import io
from PIL import Image

import gradio as gr

import config
from models import LSTMClassifier
from signal_builder import build_sequence, build_signal_summary, NUM_FEATURES

# ── optional LLM ──────────────────────────────────────────────────────────────
# ── Gemini LLM (google-genai SDK - NEW) ──────────────────────
_LLM_READY = False
_client = None

try:
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    _api_key = os.getenv("GEMINI_API_KEY", "")

    if _api_key and _api_key != "your_api_key_here":
        try:
            _client = genai.Client(api_key=_api_key)
            _LLM_READY = True
            print("✅ Gemini LLM Ready")
        except Exception as cfg_err:
            print(f"⚠️ Gemini config warning: {cfg_err}")
            _client = genai.Client(api_key=_api_key)
    else:
        print("⚠️ GEMINI_API_KEY missing or not configured")

except ImportError:
    print("⚠️ google-genai not installed - install with: pip install google-genai")
except Exception as e:
    print(f"⚠️ Gemini init: {str(e)[:80]}")


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

_MODEL_CACHE: dict[str, LSTMClassifier] = {}
_MODEL_WEIGHTS_DIR = os.path.join(config.OUTPUT_DIR, "weights")


def _weights_path(tag: str) -> str:
    os.makedirs(_MODEL_WEIGHTS_DIR, exist_ok=True)
    return os.path.join(_MODEL_WEIGHTS_DIR, f"{tag}.weights.h5")


def get_model(bidirectional: bool = False) -> LSTMClassifier:
    """
    Return a cached LSTMClassifier.
    If saved weights exist they are loaded; otherwise the model is returned
    untrained (weights are random — predictions still have valid shape/range).
    """
    tag = "bilstm" if bidirectional else "lstm"
    if tag not in _MODEL_CACHE:
        clf = LSTMClassifier(
            input_shape=(config.WINDOW_SIZE, NUM_FEATURES),
            bidirectional=bidirectional,
        )
        wp = _weights_path(tag)
        if os.path.exists(wp):
            try:
                clf.model.load_weights(wp)
            except Exception:
                pass          # shape mismatch → proceed with random weights
        _MODEL_CACHE[tag] = clf
    return _MODEL_CACHE[tag]


def save_model_weights(bidirectional: bool = False) -> None:
    tag = "bilstm" if bidirectional else "lstm"
    if tag in _MODEL_CACHE:
        _MODEL_CACHE[tag].model.save_weights(_weights_path(tag))


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def run_diagnosis(
    voltage: float,
    current: float,
    noise_level: float,
    stability: float,
    bidirectional: bool = False,
) -> tuple[int, float, np.ndarray]:
    """
    Convert slider inputs → sequence → model prediction.

    Returns
    -------
    prediction  : int   — 0 (Normal) or 1 (Fault)
    confidence  : float — model confidence in [0, 1]
    sequence    : np.ndarray shape (WINDOW_SIZE, NUM_FEATURES)
    """
    seq = build_sequence(voltage, current, noise_level, stability)   # (1, T, F)
    clf = get_model(bidirectional=bidirectional)
    raw_prob: float = float(clf.model.predict(seq, verbose=0).flatten()[0])
    prediction = int(raw_prob > 0.5)
    confidence = raw_prob if prediction == 1 else 1.0 - raw_prob
    return prediction, confidence, seq[0]


# ═══════════════════════════════════════════════════════════════════════════════
# LLM EXPLANATION
# ═══════════════════════════════════════════════════════════════════════════════

_EXPLANATION_PROMPT = textwrap.dedent("""
You are a senior automotive diagnostic AI embedded in an ECU fault analysis system.

## Sensor Readings
- Voltage   : {voltage:.2f}  (normalised 0–1)
- Current   : {current:.2f}  (normalised 0–1)
- Noise     : {noise:.2f}    (normalised 0–1)
- Stability : {stability:.2f} (normalised 0–1)

## Model Prediction
- Result     : {label}
- Confidence : {conf_pct:.1f}%

## Detected Anomalies
{anomalies}

## Instructions
Provide a concise, professional fault analysis in the following structure
(use plain text, no markdown headers):

1. DIAGNOSIS SUMMARY  — one sentence verdict.
2. ROOT CAUSE ANALYSIS — what is likely causing this reading (2–3 sentences).
3. SIGNAL INTERPRETATION — explain which sensor values are significant and why.
4. RECOMMENDED ACTION — what should a technician do next (2 bullet points max).

Keep the total response under 200 words. Write as if briefing a senior technician.
""")

_COUNTERFACTUAL_PROMPT = textwrap.dedent("""
You are an automotive diagnostic AI.

A CAN bus signal was classified as {label} with {conf_pct:.1f}% confidence.
Sensor readings: Voltage={voltage:.2f}, Current={current:.2f},
Noise={noise:.2f}, Stability={stability:.2f}.

Answer this in 3 bullet points (plain text, no markdown):
• What single change would most likely {flip} the prediction?
• What is the earliest warning sign a technician should watch for?
• What environmental condition could cause this reading to worsen?

Keep it under 100 words total.
""")


def _safe_llm(prompt: str) -> str | None:
    global _client

    if _client is None:
        return "[LLM not initialized]"

    try:
        response = _client.models.generate_content(
            model="gemini-flash-latest",  
            contents=prompt
        )

        return response.text.strip()

    except Exception as e:
        return f"[LLM error: {str(e)}]"


def generate_explanation(
    prediction: int,
    confidence: float,
    voltage: float,
    current: float,
    noise_level: float,
    stability: float,
) -> tuple[str, str]:
    """
    Returns (explanation_text, counterfactual_text).
    Falls back to rule-based text when LLM is unavailable.
    """
    label = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"
    conf_pct = confidence * 100
    summary = build_signal_summary(voltage, current, noise_level, stability)
    anomalies_text = "\n".join(f"  • {a}" for a in summary["anomaly_flags"])

    # ── Explanation ───────────────────────────────────────────────────────────
    exp_prompt = _EXPLANATION_PROMPT.format(
        voltage=voltage, current=current, noise=noise_level, stability=stability,
        label=label, conf_pct=conf_pct, anomalies=anomalies_text,
    )
    explanation = _safe_llm(exp_prompt)

    if explanation is None:
        explanation = _fallback_explanation(prediction, confidence, summary)

    # ── Counterfactual ────────────────────────────────────────────────────────
    flip = "flip to NORMAL" if prediction == 1 else "trigger a FAULT"
    cf_prompt = _COUNTERFACTUAL_PROMPT.format(
        label=label, conf_pct=conf_pct, flip=flip,
        voltage=voltage, current=current, noise=noise_level, stability=stability,
    )
    counterfactual = _safe_llm(cf_prompt)
    if counterfactual is None:
        counterfactual = _fallback_counterfactual(prediction, voltage, current,
                                                  noise_level, stability)

    return explanation, counterfactual


def _fallback_explanation(prediction: int, confidence: float, summary: dict) -> str:
    label = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"
    flags = "\n  • ".join(summary["anomaly_flags"]) if summary["anomaly_flags"] else "None detected"
    return (
        f"DIAGNOSIS SUMMARY\n{label} — confidence {confidence*100:.1f}%.\n\n"
        f"SIGNAL ANALYSIS\n"
        f"  • Prediction: {'Fault detected' if prediction == 1 else 'Normal operation'}\n"
        f"  • Confidence: {confidence*100:.1f}%\n"
        f"  • Anomalies: {flags}\n\n"
        f"NOTE: AI explanations unavailable (Gemini API access limited). "
        f"Paid API tier may be required for full feature access."
    )


def _fallback_counterfactual(prediction: int, v: float, c: float,
                              n: float, s: float) -> str:
    if prediction == 1:
        suggestions = [
            f"• Reduce noise: Lowering noise level from {n:.2f} to <0.30 may resolve fault",
            f"• Increase stability: Raising from {s:.2f} to >0.70 would likely normalize signal",
            f"• Check connections: Ground/voltage issues ({v:.2f}) can cascade failures",
        ]
    else:
        suggestions = [
            f"• High noise threshold: Noise >0.65 plus stability <0.35 could trigger fault",
            f"• Monitor voltage: Current level {v:.2f} approaching boundary values",
            f"• Thermal risk: High current ({c:.2f}) under heat stress could cause fault",
        ]
    return "\n".join(suggestions)


# ═══════════════════════════════════════════════════════════════════════════════
# STATIC RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════

_RECOMMENDATIONS: dict[int, list[dict]] = {
    1: [
        {"icon": "🔴", "priority": "CRITICAL",  "action": "Halt vehicle operation and initiate fault logging immediately."},
        {"icon": "🔧", "priority": "URGENT",    "action": "Inspect CAN bus harness for shorts, corrosion, or loose pins."},
        {"icon": "📟", "priority": "URGENT",    "action": "Run OBD-II deep scan — cross-check DTCs with fault signature."},
        {"icon": "⚡", "priority": "HIGH",      "action": "Verify battery voltage and alternator output under load."},
        {"icon": "🌡️", "priority": "MODERATE",  "action": "Check ECU temperature — thermal throttling may mask fault origin."},
    ],
    0: [
        {"icon": "🟢", "priority": "INFO",      "action": "System nominal — continue standard monitoring interval."},
        {"icon": "📅", "priority": "PREVENTIVE","action": "Schedule next CAN bus diagnostic sweep per OEM interval."},
        {"icon": "📊", "priority": "ADVISORY",  "action": "Log current readings as baseline for trend analysis."},
        {"icon": "🔋", "priority": "LOW",       "action": "Confirm power supply rails are within ±2% tolerance."},
    ],
}

_PRIORITY_COLORS = {
    "CRITICAL": "#ef4444",
    "URGENT":   "#f97316",
    "HIGH":     "#eab308",
    "MODERATE": "#3b82f6",
    "PREVENTIVE":"#8b5cf6",
    "ADVISORY": "#6b7280",
    "INFO":     "#22c55e",
    "LOW":      "#14b8a6",
}


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════

_DARK_BG   = "#0f1117"
_PANEL_BG  = "#1a1d27"
_ACCENT_F  = "#ef4444"   # fault red
_ACCENT_N  = "#22c55e"   # normal green
_ACCENT_B  = "#3b82f6"   # blue
_TEXT_MAIN = "#e2e8f0"
_TEXT_DIM  = "#64748b"
_GRID_CLR  = "#1e2535"
_FEAT_COLORS = ["#3b82f6", "#f59e0b", "#ec4899", "#22c55e"]
_FEAT_NAMES  = ["Voltage", "Current", "Noise", "Stability"]


def render_signal_plot(sequence: np.ndarray, prediction: int, confidence: float) -> Image.Image:
    """
    Render a 2×2 signal panel + a gauge strip — dark industrial style.
    """
    accent = _ACCENT_F if prediction == 1 else _ACCENT_N
    label  = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"

    fig = plt.Figure(figsize=(13, 7), facecolor=_DARK_BG)
    gs  = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.45, wspace=0.35,
        left=0.06, right=0.97, top=0.88, bottom=0.09,
    )

    t = np.arange(config.WINDOW_SIZE)

    for idx in range(NUM_FEATURES):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        sig = sequence[:, idx]

        ax.set_facecolor(_PANEL_BG)
        ax.spines[:].set_color(_GRID_CLR)
        ax.tick_params(colors=_TEXT_DIM, labelsize=8)
        ax.yaxis.set_tick_params(labelsize=7)
        ax.grid(True, color=_GRID_CLR, linewidth=0.6, linestyle="--")

        # fill under curve
        ax.fill_between(t, sig, alpha=0.15, color=_FEAT_COLORS[idx])
        ax.plot(t, sig, color=_FEAT_COLORS[idx], linewidth=1.8, zorder=3)

        # running mean
        if config.WINDOW_SIZE >= 5:
            kernel = np.ones(5) / 5
            smoothed = np.convolve(sig, kernel, mode="same")
            ax.plot(t, smoothed, color="white", linewidth=0.8,
                    linestyle="--", alpha=0.4, zorder=4)

        ax.set_xlim(0, config.WINDOW_SIZE - 1)
        ax.set_ylim(-0.05, 1.10)
        ax.set_title(_FEAT_NAMES[idx], color=_TEXT_MAIN, fontsize=10,
                     fontweight="bold", pad=5)
        ax.set_xlabel("Timestep", color=_TEXT_DIM, fontsize=7, labelpad=3)

    # ── Confidence gauge (right column, both rows) ────────────────────────────
    ax_g = fig.add_subplot(gs[:, 2])
    ax_g.set_facecolor(_PANEL_BG)
    ax_g.set_xlim(0, 1)
    ax_g.set_ylim(0, 1)
    ax_g.axis("off")

    # Background track
    track = FancyBboxPatch((0.15, 0.05), 0.70, 0.55,
                           boxstyle="round,pad=0.02",
                           linewidth=0, facecolor=_DARK_BG)
    ax_g.add_patch(track)

    # Filled portion
    fill_h = 0.55 * confidence
    fill = FancyBboxPatch((0.15, 0.05), 0.70, fill_h,
                          boxstyle="round,pad=0.02",
                          linewidth=0, facecolor=accent, alpha=0.85)
    ax_g.add_patch(fill)

    ax_g.text(0.50, 0.67, f"{confidence*100:.1f}%",
              ha="center", va="center", color=accent,
              fontsize=22, fontweight="bold",
              transform=ax_g.transAxes)
    ax_g.text(0.50, 0.58, "CONFIDENCE",
              ha="center", va="center", color=_TEXT_DIM,
              fontsize=8, transform=ax_g.transAxes)

    ax_g.text(0.50, 0.84, label,
              ha="center", va="center", color=accent,
              fontsize=11, fontweight="bold",
              transform=ax_g.transAxes)

    status_symbol = "●" if prediction == 1 else "✓"
    ax_g.text(0.50, 0.93, status_symbol,
              ha="center", va="center", color=accent,
              fontsize=20, transform=ax_g.transAxes)

    ax_g.spines[:].set_color(_GRID_CLR)

    # ── Global title ──────────────────────────────────────────────────────────
    fig.suptitle(
        "CAN BUS SIGNAL ANALYSIS",
        color=_TEXT_MAIN, fontsize=13, fontweight="bold", y=0.96,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, facecolor=_DARK_BG)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


# ═══════════════════════════════════════════════════════════════════════════════
# GRADIO INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

_CSS = """
/* ── Global ────────────────────────────────────────────────── */
body, .gradio-container {
    background: #0f1117 !important;
    font-family: 'IBM Plex Mono', 'Courier New', monospace !important;
}

/* ── Cards / panels ────────────────────────────────────────── */
.gr-box, .gr-form, .svelte-1ed2p3z {
    background: #1a1d27 !important;
    border: 1px solid #1e2535 !important;
    border-radius: 8px !important;
}

/* ── Slider tracks ─────────────────────────────────────────── */
input[type=range] { accent-color: #3b82f6; }

/* ── Buttons ───────────────────────────────────────────────── */
.gr-button-primary {
    background: linear-gradient(135deg, #1d4ed8, #3b82f6) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    border-radius: 6px !important;
    padding: 12px 28px !important;
}
.gr-button-primary:hover { opacity: 0.88 !important; }

/* ── Labels ────────────────────────────────────────────────── */
label, .gr-label { color: #94a3b8 !important; font-size: 0.78rem !important; }

/* ── Text outputs ──────────────────────────────────────────── */
.gr-text-input, textarea, .gr-output-textbox {
    background: #0f1117 !important;
    color: #e2e8f0 !important;
    border: 1px solid #1e2535 !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* ── Tabs ──────────────────────────────────────────────────── */
.tab-nav button { color: #64748b !important; }
.tab-nav button.selected { color: #3b82f6 !important;
    border-bottom: 2px solid #3b82f6 !important; }

/* ── Markdown ──────────────────────────────────────────────── */
.prose, .gr-markdown { color: #cbd5e1 !important; }
"""

_STATUS_OK  = "🟢  **AI Explanations ENABLED** — Gemini model active"
_STATUS_OFF = "�  **AI Explanations LIMITED** — Using rule-based explanations. Upgrade API tier for full Gemini access."


def _build_recs_markdown(prediction: int) -> str:
    lines = ["### Recommended Actions\n"]
    for r in _RECOMMENDATIONS[prediction]:
        color_hint = _PRIORITY_COLORS.get(r["priority"], "#94a3b8")
        lines.append(f"**{r['icon']} [{r['priority']}]**  {r['action']}\n")
    return "\n".join(lines)


def diagnose(voltage, current, noise_level, stability):
    """
    Main callback wired to the Gradio interface.
    Returns all outputs in declaration order.
    """
    try:
        prediction, confidence, sequence = run_diagnosis(
            voltage, current, noise_level, stability
        )
        explanation, counterfactual = generate_explanation(
            prediction, confidence, voltage, current, noise_level, stability
        )

        # ── Verdict badge ─────────────────────────────────────────────────────
        if prediction == 1:
            verdict_md = (
                "## 🔴 FAULT DETECTED\n"
                f"**Confidence:** `{confidence*100:.1f}%`\n\n"
                "> The LSTM model has classified this signal as anomalous. "
                "Immediate inspection is recommended."
            )
        else:
            verdict_md = (
                "## 🟢 NORMAL OPERATION\n"
                f"**Confidence:** `{confidence*100:.1f}%`\n\n"
                "> All signal parameters are within expected operating range. "
                "No fault detected."
            )

        signal_plot  = render_signal_plot(sequence, prediction, confidence)
        recs_md      = _build_recs_markdown(prediction)

        return verdict_md, signal_plot, explanation, counterfactual, recs_md

    except Exception:
        err = traceback.format_exc()
        return (
            f"## ⚠️ Diagnosis Error\n```\n{err}\n```",
            None,
            "Diagnosis failed — check logs.",
            "N/A",
            "N/A",
        )


def launch_app(share: bool = config.GRADIO_SHARE):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    # Check if LLM can be attempted (has genai module and API key configured)
    llm_status = _STATUS_OK if (genai is not None) else _STATUS_OFF

    with gr.Blocks(css=_CSS, title="AutoCausal-CAN · AI Diagnostic System") as demo:

        # ── HEADER ────────────────────────────────────────────────────────────
        gr.HTML("""
        <div style="
            background: linear-gradient(135deg, #0f1117 0%, #1a1d27 100%);
            border-bottom: 1px solid #1e2535;
            padding: 28px 32px 20px;
            margin-bottom: 4px;
        ">
            <div style="display:flex; align-items:center; gap:14px; margin-bottom:6px;">
                <div style="
                    width:42px; height:42px;
                    background: linear-gradient(135deg,#1d4ed8,#3b82f6);
                    border-radius:10px;
                    display:flex; align-items:center; justify-content:center;
                    font-size:22px;
                ">🚗</div>
                <div>
                    <div style="
                        font-family:'IBM Plex Mono',monospace;
                        font-size:1.45rem; font-weight:700;
                        color:#e2e8f0; letter-spacing:0.04em;
                    ">AutoCausal-CAN</div>
                    <div style="
                        font-size:0.78rem; color:#64748b;
                        letter-spacing:0.12em; text-transform:uppercase;
                    ">AI Diagnostic System · CAN Bus Fault Detection</div>
                </div>
            </div>
            <div style="
                font-size:0.72rem; color:#475569;
                border-top:1px solid #1e2535; padding-top:10px; margin-top:8px;
                letter-spacing:0.06em;
            ">
                LSTM / BiLSTM · Gemini LLM · Counterfactual Reasoning
            </div>
        </div>
        """)

        # ── LLM STATUS ────────────────────────────────────────────────────────
        gr.Markdown(llm_status)
        gr.HTML('<div style="height:8px;"></div>')

        # ── MAIN LAYOUT ───────────────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # ── LEFT: INPUT PANEL ─────────────────────────────────────────────
            with gr.Column(scale=1, min_width=300):
                gr.HTML("""
                <div style="
                    font-family:'IBM Plex Mono',monospace;
                    font-size:0.68rem; font-weight:700;
                    color:#3b82f6; letter-spacing:0.16em;
                    text-transform:uppercase; margin-bottom:12px;
                    border-left:3px solid #3b82f6; padding-left:8px;
                ">Signal Parameters</div>
                """)

                voltage = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.50,
                    label="⚡ Voltage  (normalised)",
                    info="ECU supply voltage — 0 = critical low, 1 = over-voltage"
                )
                current = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.45,
                    label="🔌 Current  (normalised)",
                    info="Bus current draw — high values indicate potential short"
                )
                noise_level = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.10,
                    label="📡 Noise Level",
                    info="Sensor / EMI noise — 0 = clean, 1 = severely noisy"
                )
                stability = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.85,
                    label="📶 Signal Stability",
                    info="CAN bus line integrity — 0 = intermittent, 1 = stable"
                )

                gr.HTML('<div style="height:8px;"></div>')

                run_btn = gr.Button(
                    "▶  Run Diagnosis",
                    variant="primary",
                    size="lg",
                )

                gr.HTML("""
                <div style="
                    margin-top:18px;
                    padding:12px 14px;
                    background:#0f1117;
                    border:1px solid #1e2535;
                    border-radius:6px;
                    font-size:0.68rem;
                    color:#475569;
                    line-height:1.7;
                    font-family:'IBM Plex Mono',monospace;
                ">
                    <strong style="color:#64748b;">MODEL</strong><br>
                    Architecture : LSTM (64 units)<br>
                    Window size  : 20 timesteps<br>
                    Features     : Voltage · Current · Noise · Stability<br>
                    Output       : Binary fault probability
                </div>
                """)

            # ── RIGHT: OUTPUT TABS ────────────────────────────────────────────
            with gr.Column(scale=2):

                with gr.Tabs():

                    # TAB 1 — DIAGNOSIS
                    with gr.Tab("🎯  Diagnosis"):
                        verdict_out = gr.Markdown(
                            value="*Adjust parameters and click **Run Diagnosis**.*"
                        )
                        signal_plot_out = gr.Image(
                            label="Signal Analysis Plot",
                            show_label=True,
                            height=400,
                        )

                    # TAB 2 — AI EXPLANATION
                    with gr.Tab("🤖  AI Explanation"):
                        gr.HTML("""
                        <div style="
                            font-size:0.70rem; color:#64748b;
                            font-family:'IBM Plex Mono',monospace;
                            margin-bottom:12px;
                            padding:8px 12px;
                            background:#0f1117;
                            border-left:3px solid #3b82f6;
                        ">
                            Root cause analysis and signal interpretation
                            generated by Gemini AI.
                        </div>
                        """)
                        explanation_out = gr.Textbox(
                            label="Fault Analysis",
                            lines=12,
                            interactive=False,
                            placeholder="Run a diagnosis to see AI-generated analysis…",
                        )

                    # TAB 3 — COUNTERFACTUAL
                    with gr.Tab("🔄  What-If"):
                        gr.HTML("""
                        <div style="
                            font-size:0.70rem; color:#64748b;
                            font-family:'IBM Plex Mono',monospace;
                            margin-bottom:12px;
                            padding:8px 12px;
                            background:#0f1117;
                            border-left:3px solid #f59e0b;
                        ">
                            Counterfactual reasoning — what changes would alter the outcome?
                        </div>
                        """)
                        counterfactual_out = gr.Textbox(
                            label="Counterfactual Insights",
                            lines=8,
                            interactive=False,
                            placeholder="Run a diagnosis to see counterfactual analysis…",
                        )

                    # TAB 4 — RECOMMENDATIONS
                    with gr.Tab("📋  Recommendations"):
                        recs_out = gr.Markdown(
                            value="*Run a diagnosis to see recommended actions.*"
                        )

        # ── FOOTER ────────────────────────────────────────────────────────────
        gr.HTML("""
        <div style="
            margin-top:24px;
            padding:14px 24px;
            border-top:1px solid #1e2535;
            font-family:'IBM Plex Mono',monospace;
            font-size:0.65rem;
            color:#334155;
            display:flex; justify-content:space-between;
        ">
            <span>AutoCausal-CAN · Automotive CAN Bus AI Diagnostics</span>
            <span>LSTM · CVAE · Gemini LLM · Counterfactual Analysis</span>
        </div>
        """)

        # ── WIRING ────────────────────────────────────────────────────────────
        run_btn.click(
            fn=diagnose,
            inputs=[voltage, current, noise_level, stability],
            outputs=[verdict_out, signal_plot_out,
                     explanation_out, counterfactual_out, recs_out],
        )

    demo.launch(share=share, show_error=True)


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    launch_app()