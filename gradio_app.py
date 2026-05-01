"""
gradio_app.py  ·  AutoCausal-CAN AI Diagnostic System (UPGRADED)
═══════════════════════════════════════════════════════════════
Full AI product: Signal Generation + Detection + Counterfactual Simulation + LLM Explanation

Features:
  ✓ Manual input OR signal generation (normal/fault)
  ✓ LSTM/BiLSTM prediction with confidence
  ✓ Counterfactual transformations (reduce, increase, early recovery, delay onset, add noise)
  ✓ Multi-signal visualization (original → generated → counterfactual)
  ✓ Gemini LLM explanation with scenario context
  ✓ Workflow indicator showing pipeline progress
  ✓ Professional dark-theme UI with industrial styling
"""

from __future__ import annotations

import os
import textwrap
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gradio as gr

import config
from models import LSTMClassifier
from signal_builder import build_sequence, build_signal_summary, NUM_FEATURES
from signal_generator import (
    generate_synthetic_normal, 
    generate_synthetic_fault,
    apply_counterfactual_transformation,
    get_signal_metadata,
)
from multi_signal_visualizer import render_multi_signal_comparison, render_workflow_indicator

# ═══════════════════════════════════════════════════════════════════════════════
# LLM INITIALIZATION (Gemini via google-genai)
# ═══════════════════════════════════════════════════════════════════════════════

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
            print("✅ Gemini LLM Ready (google.genai SDK)")
        except Exception as cfg_err:
            print(f"⚠️ Gemini config warning: {cfg_err}")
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
    """Return a cached LSTMClassifier."""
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
                pass
        _MODEL_CACHE[tag] = clf
    return _MODEL_CACHE[tag]


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSIS ENGINE (ENHANCED)
# ═══════════════════════════════════════════════════════════════════════════════

def run_diagnosis(voltage, current, noise_level, stability, bidirectional=False):
    """Convert slider inputs → sequence → model prediction."""
    seq = build_sequence(voltage, current, noise_level, stability)
    clf = get_model(bidirectional=bidirectional)
    raw_prob = float(clf.model.predict(seq, verbose=0).flatten()[0])
    prediction = int(raw_prob > 0.5)
    confidence = raw_prob if prediction == 1 else 1.0 - raw_prob
    return prediction, confidence, seq[0]


def run_diagnosis_on_signal(signal):
    """Run diagnosis directly on a provided signal array."""
    clf = get_model(bidirectional=False)
    seq = signal[np.newaxis, :, :]
    raw_prob = float(clf.model.predict(seq, verbose=0).flatten()[0])
    prediction = int(raw_prob > 0.5)
    confidence = raw_prob if prediction == 1 else 1.0 - raw_prob
    return prediction, confidence


# ═══════════════════════════════════════════════════════════════════════════════
# LLM EXPLANATION PROMPTS (ENHANCED)
# ═══════════════════════════════════════════════════════════════════════════════

_EXPLANATION_PROMPT_TEMPLATE = textwrap.dedent("""
You are a senior automotive diagnostic AI embedded in an ECU fault analysis system.

## Signal Context
**Signal Type:** {signal_type}
**Generation Method:** {generation_method}
**Counterfactual Applied:** {counterfactual}

## Sensor Readings (Normalized 0-1)
- Voltage   : {voltage:.3f}
- Current   : {current:.3f}
- Noise     : {noise:.3f}
- Stability : {stability:.3f}

## Model Prediction
- Result     : {label}
- Confidence : {conf_pct:.1f}%

## Signal Statistics
{signal_stats}

## Detected Anomalies
{anomalies}

## Instructions
Provide a concise, professional fault analysis (plain text, no markdown):
1. DIAGNOSIS SUMMARY — one sentence verdict.
2. ROOT CAUSE ANALYSIS — what is causing this (2–3 sentences).
3. SIGNAL CHARACTERIZATION — which features matter and why (2 sentences).
4. RECOMMENDED ACTION — what technician should do (2 bullet points max).
Keep under 250 words.
""")

_COUNTERFACTUAL_PROMPT_TEMPLATE = textwrap.dedent("""
You are an automotive AI diagnostic expert.

## Signal Analysis
Signal classified as: {label} (Confidence: {conf_pct:.1f}%)
Voltage: {voltage:.2f}, Current: {current:.2f}, Noise: {noise:.2f}, Stability: {stability:.2f}
Scenario: {scenario_description}

## Your Task
Answer in 3 bullet points (plain text):
• What single change would most likely {flip} the prediction?
• What is the earliest warning sign a technician should detect?
• Under what environmental condition could this scenario occur?
Keep under 120 words.
""")


def _safe_llm(prompt):
    """Safely call Gemini API."""
    global _client
    if _client is None:
        return None
    try:
        response = _client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )
        return response.text.strip() if response and response.text else "[LLM: No response]"
    except Exception as e:
        return f"[LLM error: {str(e)[:100]}]"


def generate_enhanced_explanation(prediction, confidence, voltage, current, noise_level, stability,
                                  signal_type="Original", generation_method="Manual Input",
                                  counterfactual_scenario="None"):
    """Generate AI explanation with enhanced context."""
    label = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"
    conf_pct = confidence * 100
    summary = build_signal_summary(voltage, current, noise_level, stability)
    anomalies_text = "\n".join(f"  • {a}" for a in summary["anomaly_flags"])
    
    stats_text = (
        f"  • Voltage range: {summary['voltage']['min']:.3f}–{summary['voltage']['max']:.3f}\n"
        f"  • Current range: {summary['current']['min']:.3f}–{summary['current']['max']:.3f}\n"
        f"  • Noise level avg: {summary['noise_level']:.3f}\n"
        f"  • Stability avg: {summary['stability']:.3f}"
    )
    
    exp_prompt = _EXPLANATION_PROMPT_TEMPLATE.format(
        voltage=voltage, current=current, noise=noise_level, stability=stability,
        label=label, conf_pct=conf_pct, signal_type=signal_type, generation_method=generation_method,
        counterfactual=counterfactual_scenario, signal_stats=stats_text,
        anomalies=anomalies_text if anomalies_text else "  • None detected",
    )
    
    explanation = _safe_llm(exp_prompt)
    if explanation is None:
        explanation = _fallback_explanation(prediction, confidence, summary, signal_type)
    
    flip = "flip to NORMAL" if prediction == 1 else "trigger a FAULT"
    cf_prompt = _COUNTERFACTUAL_PROMPT_TEMPLATE.format(
        label=label, conf_pct=conf_pct, flip=flip, voltage=voltage, current=current,
        noise=noise_level, stability=stability,
        scenario_description=counterfactual_scenario if counterfactual_scenario != "None" else "baseline",
    )
    
    counterfactual = _safe_llm(cf_prompt)
    if counterfactual is None:
        counterfactual = _fallback_counterfactual(prediction, voltage, current, noise_level, stability, counterfactual_scenario)
    
    return explanation, counterfactual


def _fallback_explanation(prediction, confidence, summary, signal_type="Original"):
    label = "FAULT DETECTED" if prediction == 1 else "NORMAL OPERATION"
    flags = "\n  • ".join(summary["anomaly_flags"]) if summary["anomaly_flags"] else "None detected"
    return (
        f"DIAGNOSIS SUMMARY\n{label} — confidence {confidence*100:.1f}% on {signal_type.lower()} signal.\n\n"
        f"SIGNAL ANALYSIS\n  • Type: {signal_type}\n  • Prediction: {'Fault' if prediction else 'Normal'}\n"
        f"  • Confidence: {confidence*100:.1f}%\n  • Anomalies: {flags}\n\n"
        f"NOTE: Enhanced AI explanations unavailable. Upgrade API tier for Gemini-powered analysis."
    )


def _fallback_counterfactual(prediction, v, c, n, s, scenario="None"):
    baseline = f"Scenario: {scenario}\n" if scenario and scenario != "None" else ""
    if prediction == 1:
        suggestions = [
            f"• Reduce noise to <0.30 (from {n:.2f}) to likely resolve fault",
            f"• Increase stability to >0.70 (from {s:.2f}) for normalized signal",
            f"• Check voltage {v:.2f} and current {c:.2f} boundaries in hardware",
        ]
    else:
        suggestions = [
            f"• High noise >0.65 + low stability <0.35 could trigger fault",
            f"• Monitor voltage {v:.2f} — approaching boundary conditions",
            f"• High current {c:.2f} under thermal stress could cause fault",
        ]
    return baseline + "\n".join(suggestions)


# ═══════════════════════════════════════════════════════════════════════════════
# RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════

_RECOMMENDATIONS = {
    1: [
        {"icon": "🔴", "priority": "CRITICAL",  "action": "Halt vehicle operation and initiate fault logging immediately."},
        {"icon": "🔧", "priority": "URGENT",    "action": "Inspect CAN bus harness for shorts, corrosion, or loose pins."},
        {"icon": "📟", "priority": "URGENT",    "action": "Run OBD-II deep scan — cross-check DTCs with fault signature."},
        {"icon": "⚡", "priority": "HIGH",      "action": "Verify battery voltage and alternator output under load."},
        {"icon": "🌡️", "priority": "MODERATE",  "action": "Check ECU temperature — thermal throttling may mask root cause."},
    ],
    0: [
        {"icon": "🟢", "priority": "INFO",      "action": "System nominal — continue standard monitoring interval."},
        {"icon": "📅", "priority": "PREVENTIVE","action": "Schedule next CAN bus diagnostic sweep per OEM interval."},
        {"icon": "📊", "priority": "ADVISORY",  "action": "Log current readings as baseline for trend analysis."},
        {"icon": "🔋", "priority": "LOW",       "action": "Confirm power supply rails are within ±2% tolerance."},
    ],
}

_PRIORITY_COLORS = {
    "CRITICAL": "#ef4444", "URGENT": "#f97316", "HIGH": "#eab308",
    "MODERATE": "#3b82f6", "PREVENTIVE": "#8b5cf6", "ADVISORY": "#6b7280",
    "INFO": "#22c55e", "LOW": "#14b8a6",
}


# ═══════════════════════════════════════════════════════════════════════════════
# UI STYLING
# ═══════════════════════════════════════════════════════════════════════════════

_CSS = """
body, .gradio-container { background: #0f1117 !important; font-family: 'IBM Plex Mono', monospace !important; }
.gr-box, .gr-form, .svelte-1ed2p3z { background: #1a1d27 !important; border: 1px solid #1e2535 !important; border-radius: 8px !important; }
input[type=range] { accent-color: #3b82f6; }
.gr-button-primary { background: linear-gradient(135deg, #1d4ed8, #3b82f6) !important; border: none !important; color: #fff !important; font-weight: 700 !important; border-radius: 6px !important; padding: 12px 28px !important; }
.gr-button-primary:hover { opacity: 0.88 !important; }
label, .gr-label { color: #94a3b8 !important; font-size: 0.78rem !important; }
.gr-text-input, textarea, .gr-output-textbox { background: #0f1117 !important; color: #e2e8f0 !important; border: 1px solid #1e2535 !important; border-radius: 6px !important; font-family: 'IBM Plex Mono', monospace !important; }
.tab-nav button { color: #64748b !important; }
.tab-nav button.selected { color: #3b82f6 !important; border-bottom: 2px solid #3b82f6 !important; }
.prose, .gr-markdown { color: #cbd5e1 !important; }
"""

_STATUS_OK  = "🟢  **AI Explanations ENABLED** — Gemini model active"
_STATUS_OFF = "🟡  **AI Explanations LIMITED** — Using rule-based explanations. Upgrade API tier for Gemini access."


def _build_recs_markdown(prediction):
    lines = ["### Recommended Actions\n"]
    for r in _RECOMMENDATIONS[prediction]:
        lines.append(f"**{r['icon']} [{r['priority']}]**  {r['action']}\n")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DIAGNOSIS CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

def diagnose_with_generation_and_cf(voltage, current, noise_level, stability, input_mode, counterfactual_type):
    """Enhanced diagnosis with signal generation and counterfactual transformation."""
    try:
        # STEP 1: GENERATE OR USE MANUAL SIGNAL
        if input_mode == "manual":
            _, _, original_signal = run_diagnosis(voltage, current, noise_level, stability)
            signal_type = "Original (Manual)"
            generation_method = "Manual Input"
            generated_signal = None
        elif input_mode == "generate_normal":
            original_signal = generate_synthetic_normal(seed=42)
            signal_type = "Generated Normal"
            generation_method = "CVAE / Synthetic"
            generated_signal = original_signal
            voltage = float(np.mean(original_signal[:, 0]))
            current = float(np.mean(original_signal[:, 1]))
            noise_level = float(np.mean(original_signal[:, 2]))
            stability = float(np.mean(original_signal[:, 3]))
        else:  # generate_fault
            original_signal = generate_synthetic_fault(seed=42)
            signal_type = "Generated Fault"
            generation_method = "CVAE / Synthetic"
            generated_signal = original_signal
            voltage = float(np.mean(original_signal[:, 0]))
            current = float(np.mean(original_signal[:, 1]))
            noise_level = float(np.mean(original_signal[:, 2]))
            stability = float(np.mean(original_signal[:, 3]))
        
        # STEP 2: RUN DIAGNOSIS
        prediction, confidence = run_diagnosis_on_signal(original_signal)
        
        # STEP 3: APPLY COUNTERFACTUAL
        counterfactual_signal = None
        scenario_label = ""
        
        if counterfactual_type != "none":
            cf_params = {
                'reduce_intensity': {'transformation': 'reduce_intensity', 'factor': 0.5},
                'increase_intensity': {'transformation': 'increase_intensity', 'factor': 1.5},
                'early_recovery': {'transformation': 'early_recovery', 'cut': 5},
                'delay_onset': {'transformation': 'delay_onset', 'delay': 5},
                'add_noise': {'transformation': 'add_noise', 'noise_level': 0.05},
            }
            
            if counterfactual_type in cf_params:
                params = cf_params[counterfactual_type]
                counterfactual_signal = apply_counterfactual_transformation(original_signal, **params)
                scenario_map = {
                    'reduce_intensity': 'Reduce Intensity (×0.5)',
                    'increase_intensity': 'Increase Intensity (×1.5)',
                    'early_recovery': 'Early Recovery @t=5',
                    'delay_onset': 'Delay Onset (+5 steps)',
                    'add_noise': 'Add Noise (σ=0.05)',
                }
                scenario_label = scenario_map.get(counterfactual_type, "Unknown")
        
        # STEP 4: RENDER VISUALIZATION
        signal_plot = render_multi_signal_comparison(
            original_signal,
            generated_signal if input_mode != "manual" else None,
            counterfactual_signal,
            prediction, confidence,
            scenario_label=scenario_label
        )
        
        # STEP 5: LLM EXPLANATION
        explanation, counterfactual_text = generate_enhanced_explanation(
            prediction, confidence, voltage, current, noise_level, stability,
            signal_type=signal_type,
            generation_method=generation_method,
            counterfactual_scenario=scenario_label if counterfactual_signal is not None else "None",
        )
        
        # STEP 6: VERDICT & RECOMMENDATIONS
        if prediction == 1:
            verdict_md = (
                f"## 🔴 FAULT DETECTED\n"
                f"**Signal Type:** {signal_type}\n"
                f"**Confidence:** `{confidence*100:.1f}%`\n\n"
                "> The LSTM model has classified this signal as anomalous."
            )
        else:
            verdict_md = (
                f"## 🟢 NORMAL OPERATION\n"
                f"**Signal Type:** {signal_type}\n"
                f"**Confidence:** `{confidence*100:.1f}%`\n\n"
                "> All signal parameters are within expected operating range."
            )
        
        workflow = render_workflow_indicator(
            input_mode,
            has_generated=(input_mode != "manual"),
            has_counterfactual=(counterfactual_signal is not None)
        )
        
        recs_md = _build_recs_markdown(prediction)
        
        return verdict_md, signal_plot, explanation, counterfactual_text, recs_md, workflow
    
    except Exception:
        err = traceback.format_exc()
        return (
            f"## ⚠️ Diagnosis Error\n```\n{err}\n```",
            None, "Diagnosis failed.", "N/A", "N/A", "Error during analysis.",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# GRADIO INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

def launch_app(share=config.GRADIO_SHARE):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    llm_status = _STATUS_OK if _LLM_READY else _STATUS_OFF

    with gr.Blocks(css=_CSS, title="AutoCausal-CAN · AI Diagnostic System") as demo:

        # HEADER
        gr.HTML("""
        <div style="background: linear-gradient(135deg, #0f1117 0%, #1a1d27 100%); border-bottom: 2px solid #3b82f6; padding: 28px 32px 20px; margin-bottom: 4px;">
            <div style="display:flex; align-items:center; gap:14px; margin-bottom:6px;">
                <div style="width:48px; height:48px; background: linear-gradient(135deg,#1d4ed8,#3b82f6); border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:24px;">🚗</div>
                <div>
                    <div style="font-family:'IBM Plex Mono',monospace; font-size:1.6rem; font-weight:700; color:#e2e8f0; letter-spacing:0.04em;">AutoCausal-CAN</div>
                    <div style="font-size:0.8rem; color:#64748b; letter-spacing:0.12em; text-transform:uppercase;">AI-Powered CAN Signal Simulation & Diagnostic System</div>
                </div>
            </div>
            <div style="font-size:0.74rem; color:#475569; border-top:1px solid #1e2535; padding-top:10px; margin-top:8px; letter-spacing:0.06em;">Signal Generation • CVAE • LSTM/BiLSTM • Counterfactual Analysis • Gemini LLM</div>
        </div>
        """)

        gr.Markdown(llm_status)
        gr.HTML('<div style="height:8px;"></div>')

        # MAIN LAYOUT
        with gr.Row(equal_height=False):

            # LEFT: INPUT PANEL
            with gr.Column(scale=1, min_width=320):
                gr.HTML("""<div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem; font-weight:700; color:#3b82f6; letter-spacing:0.16em; text-transform:uppercase; margin-bottom:12px; border-left:3px solid #3b82f6; padding-left:8px;">Signal Source</div>""")

                input_mode = gr.Radio(
                    choices=["Manual Input", "Generate Normal", "Generate Fault"],
                    value="Manual Input",
                    label="📊  Input Mode",
                    info="Select how to provide the signal for analysis"
                )

                gr.HTML("""<div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem; font-weight:700; color:#3b82f6; letter-spacing:0.16em; text-transform:uppercase; margin-top:20px; margin-bottom:12px; border-left:3px solid #3b82f6; padding-left:8px;">Signal Parameters</div>""")

                voltage = gr.Slider(0, 1, 0.01, 0.50, label="⚡ Voltage (normalised)", info="0 = low, 1 = over-voltage")
                current = gr.Slider(0, 1, 0.01, 0.45, label="🔌 Current (normalised)", info="High values indicate short")
                noise_level = gr.Slider(0, 1, 0.01, 0.10, label="📡 Noise Level", info="0 = clean, 1 = severely noisy")
                stability = gr.Slider(0, 1, 0.01, 0.85, label="📶 Signal Stability", info="0 = intermittent, 1 = stable")

                gr.HTML('<div style="height:8px;"></div>')

                run_btn = gr.Button("▶  Run Full Analysis", variant="primary", size="lg")

                gr.HTML("""<div style="margin-top:20px; padding:14px 14px; background:#0f1117; border:1px solid #1e2535; border-radius:6px; font-size:0.7rem; color:#64748b; line-height:1.8; font-family:'IBM Plex Mono',monospace;"><strong style="color:#3b82f6;">ARCHITECTURE</strong><br>• LSTM: 64 units<br>• Window: 20 timesteps<br>• Features: 4 (V, I, N, S)<br>• Output: Fault probability</div>""")

            # RIGHT: OUTPUT TABS
            with gr.Column(scale=2.2):

                with gr.Tabs():

                    # TAB 1: DIAGNOSIS
                    with gr.Tab("🎯  Diagnosis"):
                        verdict_out = gr.Markdown(value="*Adjust parameters and click **Run Full Analysis**.*")
                        signal_plot_out = gr.Image(label="Multi-Signal Analysis Plot", show_label=True, height=420)

                    # TAB 2: AI EXPLANATION
                    with gr.Tab("🤖  AI Explanation"):
                        gr.HTML("""<div style="font-size:0.71rem; color:#64748b; font-family:'IBM Plex Mono',monospace; margin-bottom:12px; padding:10px 12px; background:#0f1117; border-left:3px solid #3b82f6;">Root cause analysis and signal interpretation generated by Gemini AI with full scenario context.</div>""")
                        explanation_out = gr.Textbox(label="Fault Analysis & Diagnosis", lines=14, interactive=False, placeholder="Run analysis to see AI-generated explanation…")

                    # TAB 3: WHAT-IF (WITH COUNTERFACTUALS)
                    with gr.Tab("🔄  What-If"):
                        gr.HTML("""<div style="font-size:0.71rem; color:#64748b; font-family:'IBM Plex Mono',monospace; margin-bottom:12px; padding:10px 12px; background:#0f1117; border-left:3px solid #f59e0b;">Apply signal transformations to explore counterfactual scenarios.</div>""")

                        counterfactual_type = gr.Dropdown(
                            ["None (Skip)", "Reduce Intensity (×0.5)", "Increase Intensity (×1.5)",
                             "Early Recovery @t=5", "Delay Onset (+5 steps)", "Add Noise (σ=0.05)"],
                            value="None (Skip)",
                            label="🔧 Counterfactual Transformation",
                            info="Select a scenario to explore what-if analysis"
                        )

                        gr.HTML('<div style="height:12px;"></div>')

                        cf_analysis_out = gr.Textbox(label="Counterfactual Analysis", lines=12, interactive=False, placeholder="Run analysis with counterfactual to see scenario-based insights…")

                    # TAB 4: RECOMMENDATIONS
                    with gr.Tab("📋  Recommendations"):
                        recs_out = gr.Markdown(value="*Run analysis to see recommended actions.*")

                    # TAB 5: WORKFLOW
                    with gr.Tab("⚙️  Workflow"):
                        gr.HTML("""<div style="font-size:0.71rem; color:#64748b; font-family:'IBM Plex Mono',monospace; margin-bottom:12px; padding:10px 12px; background:#0f1117; border-left:3px solid #a78bfa;">Pipeline status and signal processing workflow indicators.</div>""")
                        workflow_out = gr.Markdown(value="*Pipeline ready. Click Run to start analysis.*")

        # FOOTER
        gr.HTML("""<div style="margin-top:32px; padding:16px 24px; border-top:2px solid #1e2535; font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:#334155; display:flex; justify-content:space-between;"><span>AutoCausal-CAN · Automotive CAN Bus AI Diagnostics</span><span>LSTM · CVAE · Counterfactual · Gemini LLM</span></div>""")

        # WIRING
        def map_counterfactual_type(dropdown_value):
            mapping = {
                "None (Skip)": "none",
                "Reduce Intensity (×0.5)": "reduce_intensity",
                "Increase Intensity (×1.5)": "increase_intensity",
                "Early Recovery @t=5": "early_recovery",
                "Delay Onset (+5 steps)": "delay_onset",
                "Add Noise (σ=0.05)": "add_noise",
            }
            return mapping.get(dropdown_value, "none")

        def diagnose_wrapper(voltage, current, noise_level, stability, input_mode, cf_dropdown):
            cf_type = map_counterfactual_type(cf_dropdown)
            mode_map = {
                "Manual Input": "manual",
                "Generate Normal": "generate_normal",
                "Generate Fault": "generate_fault",
            }
            input_mode_mapped = mode_map.get(input_mode, "manual")
            return diagnose_with_generation_and_cf(voltage, current, noise_level, stability, input_mode_mapped, cf_type)

        run_btn.click(
            fn=diagnose_wrapper,
            inputs=[voltage, current, noise_level, stability, input_mode, counterfactual_type],
            outputs=[verdict_out, signal_plot_out, explanation_out, cf_analysis_out, recs_out, workflow_out],
        )

    demo.launch(share=share, show_error=True)


if __name__ == "__main__":
    launch_app()
