# 🚀 QUICK START GUIDE

## Launch the Enhanced Dashboard

### Step 1: Activate Virtual Environment
```bash
cd /home/ashwin/AutoCausal
source venv/bin/activate
```

### Step 2: Start the Application
```bash
python gradio_app.py
```

**Expected Output:**
```
✅ Gemini LLM Ready (google.genai SDK)
✅ gradio_app imported successfully
Running on local URL:  http://127.0.0.1:7860
```

### Step 3: Access in Browser
Open: **http://127.0.0.1:7860**

---

## 🎯 USAGE EXAMPLES

### Example 1: Manual Diagnosis (Classic Mode)

1. **Select Input Mode**: "Manual Input"
2. **Adjust Sliders**:
   - Voltage: 0.50
   - Current: 0.45
   - Noise Level: 0.10
   - Stability: 0.85
3. **Click**: "▶ Run Full Analysis"
4. **View Results**:
   - 🎯 Diagnosis tab: Verdict badge + single signal plot
   - 🤖 AI Explanation: Root cause analysis
   - 🔄 What-If: Counterfactual suggestions
   - 📋 Recommendations: Action items

---

### Example 2: Generate Normal Signal with Noise Scenario

1. **Select Input Mode**: "Generate Normal"
2. **Select Counterfactual**: "Add Noise (σ=0.05)"
3. **Click**: "▶ Run Full Analysis"
4. **View Results**:
   - Multi-signal plot shows 3 channels:
     - LEFT: Generated normal signal
     - MIDDLE: (same as original in this case)
     - RIGHT: Signal with added noise
   - 🎯 Shows prediction on ORIGINAL signal
   - 🤖 AI Explanation includes: "Generated Normal signal with noise added scenario"
   - 📋 Recommendations adapt to scenario
   - ⚙️ Workflow shows: "Generated Normal → Counterfactual Applied → Analysis Complete"

---

### Example 3: Generate Fault Signal with Early Recovery What-If

1. **Select Input Mode**: "Generate Fault"
2. **Select Counterfactual**: "Early Recovery @t=5"
3. **Click**: "▶ Run Full Analysis"
4. **View Results**:
   - Multi-signal plot shows:
     - Generated FAULT signal
     - Counterfactual version where signal flattens at timestep 5 (simulated recovery)
   - Confidence gauge updates based on original fault
   - LLM analysis includes scenario context
   - Workflow indicator shows full pipeline

---

### Example 4: Explore Multiple Scenarios (Same Signal)

1. **Select Mode**: "Generate Fault"
2. **Don't select Counterfactual** ("None (Skip)")
3. **Click**: "▶ Run Full Analysis"
4. **Note the Prediction**: Likely FAULT with high confidence
5. **Now Change Counterfactual** to "Reduce Intensity (×0.5)"
6. **Click**: "▶ Run Full Analysis" again
7. **Compare**:
   - What factors might reduce the fault?
   - Did reducing intensity change the prediction?
   - What does LLM say about this scenario?

---

## 📊 INTERFACE TOUR

### Left Panel (Input)
```
┌─────────────────────────────┐
│  📊 Input Mode              │
│  ○ Manual Input             │  ← Select input source
│  ○ Generate Normal          │
│  ○ Generate Fault           │
├─────────────────────────────┤
│  Signal Parameters          │
│  ⚡ Voltage: [0-----|•]     │
│  🔌 Current: [0-----|•]    │
│  📡 Noise Level: [•--------]│
│  📶 Stability: [--------|•] │
├─────────────────────────────┤
│  ▶ Run Full Analysis        │
├─────────────────────────────┤
│  Model Architecture Info    │
│  • LSTM: 64 units           │
│  • Window: 20 timesteps     │
│  • Features: 4              │
└─────────────────────────────┘
```

### Right Panel (Output Tabs)

```
┌──────────────────────────────────────────────────────┐
│ 🎯 Diagnosis | 🤖 AI Explanation | 🔄 What-If | ... │
├──────────────────────────────────────────────────────┤
│                                                      │
│  🎯 Diagnosis Tab:                                  │
│  ┌──────────────┐        ┌──────────────────┐      │
│  │ 🟢 NORMAL    │        │ Signal Plots:    │      │
│  │ Confidence: │        │ [4-feature grid] │      │
│  │ 45.3%       │        │ + Gauge          │      │
│  └──────────────┘        └──────────────────┘      │
│                                                      │
│  🤖 AI Explanation:                                │
│  "DIAGNOSIS SUMMARY: Normal operation..."          │
│  "ROOT CAUSE: Signal parameters within..."         │
│  [Full Gemini-powered analysis]                    │
│                                                      │
│  🔄 What-If / Counterfactual:                      │
│  🔧 Transformation: [Dropdown ▼]                   │
│  • Reduce Intensity (×0.5)                         │
│  • Increase Intensity                              │
│  • Early Recovery...                               │
│  [Analysis specific to counterfactual]             │
│                                                      │
│  📋 Recommendations:                               │
│  🟢 [INFO] System nominal — continue monitoring    │
│  📅 [PREVENTIVE] Schedule next diagnostic          │
│                                                      │
│  ⚙️ Workflow:                                       │
│  **Workflow:** 🟢 Manual Input → ✓ Signal Ready    │
│  → 📈 Analysis Complete                            │
└──────────────────────────────────────────────────────┘
```

---

## 🔄 SIGNAL TYPES EXPLAINED

### Manual Input (Original Mode)
- **Use Case**: Direct testing with slider values
- **Sliders Represent**: V, I, N, S parameters
- **Visualization**: Single signal plot
- **LLM Context**: "Manual Input"

### Generate Normal
- **Creates**: Realistic normal CAN signal
  - Moderate voltage (0.45-0.55)
  - Low-moderate current (0.30-0.50)
  - Low noise (0.01-0.08)
  - High stability (0.80-0.95)
- **Use Case**: Baseline testing, normal condition modeling
- **Visualization**: Original + Counterfactual
- **LLM Context**: "Generated Normal signal"

### Generate Fault
- **Creates**: One of 5 fault types (random):
  1. **Overvoltage**: V=0.80-0.98, high noise + low stability
  2. **Undervoltage**: V=0.05-0.25, high current + chaos
  3. **Instability**: Low stability (0.10-0.40)
  4. **Noise Spike**: High noise (0.50-0.90)
  5. **Combination**: Multiple fault indicators
- **Use Case**: Fault scenario testing, what-if analysis
- **Visualization**: Original + Counterfactual
- **LLM Context**: "Generated Fault signal"

---

## 🔧 COUNTERFACTUAL TRANSFORMATIONS

| Transformation | Effect | What-If Question |
|---|---|---|
| **None (Skip)** | No change | Baseline analysis |
| **Reduce Intensity** | × 0.5 | What if fault was less severe? |
| **Increase Intensity** | × 1.5 | What if fault was worse? |
| **Early Recovery** | Flatten @ t=5 | What if issue resolved at t=5? |
| **Delay Onset** | Shift +5 steps | What if fault started later? |
| **Add Noise** | + N(0, 0.05) | What if measurement noise increased? |

---

## 📈 INTERPRETING RESULTS

### Confidence Score
- **80-100%**: High confidence in prediction
- **50-80%**: Moderate confidence
- **<50%**: Uncertain

### Model Prediction
- **🔴 FAULT DETECTED**: Anomaly found, inspect immediately
- **🟢 NORMAL**: System operating within normal range

### Signal Statistics
- **Voltage Range**: Shows min/max across window
- **Current Range**: Power consumption limits
- **Noise Level**: Measurement quality (0=clean, 1=compromised)
- **Stability**: Line integrity (0=intermittent, 1=stable)

---

## ✨ ADVANCED FEATURES

### Scenario Comparison
Run analysis twice with different counterfactuals:
1. First run: "Reduce Intensity"
2. Second run: "Increase Intensity"
3. Compare predictions and explanations
4. Understand sensitivity to each feature

### What-If Analysis
1. Generate a fault signal
2. Try each counterfactual
3. See which transformation most affects the prediction
4. Identify most critical fault indicators

### Generator Validation
1. Generate Normal → Should show low fault confidence
2. Generate Fault → Should show high fault confidence
3. If predictable, generator matches training distribution

---

## 🐛 TROUBLESHOOTING

### "LLM Error: ..."
**Cause**: Gemini API rate limit or connection issue
**Fix**: System falls back to rule-based explanations (still functional)

### Plot doesn't update
**Cause**: Refresh browser cache
**Fix**: Press F5 or Ctrl+Shift+R for hard refresh

### "Generate" always produces same signal
**Cause**: seed=42 ensures reproducibility
**Fix**: This is intentional - same seed = same signal

### Sliders not working in Generate mode
**Cause**: Correct behavior - sliders ignored when "Generate" mode active
**Fix**: Switch to "Manual Input" mode to use sliders

---

## 🎓 LEARNING PATHS

### Path 1: Understanding Fault Detection
1. Keep mode "Manual Input"
2. Gradually increase noise from 0 → 1
3. Observe when prediction changes to FAULT
4. Note confidence changes
5. Read AI explanations for threshold patterns

### Path 2: Scenario Analysis
1. Generate Fault
2. Apply each counterfactual
3. Compare LLM explanations
4. Identify which features most affect prediction
5. Test fault sensitivity

### Path 3: Signal Generation Validation
1. Generate Normal 10 times → All should be low fault
2. Generate Fault 10 times → All should be high fault
3. If consistent, generator working correctly
4. If variable, check signal_builder.py randomness

---

## 📞 SUPPORT

All features are:
- ✅ Fully integrated
- ✅ Error-handled
- ✅ Fallback-protected
- ✅ UI-tested

If experiencing issues:
1. Check console output for error messages
2. Verify Gemini API key in `.env`
3. Try hard browser refresh (F5)
4. Restart app: `python gradio_app.py`

---

## 🎉 YOU'RE READY!

Your AutoCausal-CAN system is now:
- 🤖 AI-powered (Gemini LLM)
- 📊 Visualization-rich (multi-signal plots)
- 🔄 Counterfactual-enabled (what-if analysis)
- 🎨 Professionally designed (5-tab UI, dark theme)
- 🚀 Production-ready (error handling, fallbacks)

**Next Step**: Launch `python gradio_app.py` and explore! 🚗💨
