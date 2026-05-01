# 🚀 AutoCausal-CAN Quick Reference

## Installation (2 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup Gemini (optional)
cp .env.example .env
# Add your API key from https://makersuite.google.com/app/apikeys

# 3. Launch dashboard
python gradio_app.py
```

Visit: http://localhost:7860

---

## Using the Dashboard

### Step 1: Upload CSV
- Click "📁 Upload CSV Dataset"
- Select `Power_wire.csv` or `Spark_plug.csv`

### Step 2: Configure
- **Dataset Type:** Power Wire / Spark Plug / Combined
- **Sample Index:** Choose which sample (0-100)

### Step 3: Analyze
- Click "🔍 Analyze Sample" → Get prediction for ONE sample
- Click "📊 Analyze All" → Get stats for ENTIRE dataset

### Step 4: View Results
- **Tab 1:** Prediction + Confidence + Signal Plot
- **Tab 2:** AI Explanation (if API key configured)
- **Tab 3:** Counterfactual Insights (if API key configured)
- **Tab 4:** Dataset Summary

---

## Using in Code

### Option A: Dashboard Only
```bash
python gradio_app.py
```

### Option B: Example Script
```bash
python llm_integration_example.py data/Power_wire.csv "Power Wire"
```

### Option C: Integration
```python
from llm.explanation import explain_fault, create_signal_summary
from llm.gemini_client import initialize_gemini

initialize_gemini()
summary = create_signal_summary(signal_data)
explanation = explain_fault(prediction, summary, confidence)
print(explanation)
```

---

## File Structure

```
AutoCausal/
├── llm/
│   ├── __init__.py                    # Module init
│   ├── gemini_client.py              # LLM API
│   └── explanation.py                # Explanations
├── data/
│   ├── Power_wire.csv
│   └── Spark_plug.csv
├── models.py                         # LSTM/BiLSTM
├── data_utils.py                     # Preprocessing
├── main.py                           # Original pipeline
├── gradio_app.py                     # Dashboard (NEW)
├── llm_integration_example.py        # Example (NEW)
├── config.py
├── requirements.txt                  # (UPDATED)
├── .env.example                      # (NEW)
├── .gitignore                        # (NEW)
├── SETUP_GUIDE.md                    # Full setup
├── LLM_INTEGRATION.md                # Technical docs
└── CHANGES_SUMMARY.md                # What changed
```

---

## Configuration

### API Key Setup
1. Visit: https://makersuite.google.com/app/apikeys
2. Create new API key
3. Copy to `.env`:
```env
GEMINI_API_KEY=your_key_here
```

### Optional: Change Port
In `gradio_app.py`, modify:
```python
demo.launch(share=share, server_port=7861)  # Use port 7861 instead
```

---

## Expected Accuracy

| Dataset | Model | Accuracy |
|---------|-------|----------|
| Power Wire | LSTM | ~99.39% |
| Spark Plug | LSTM | ~99.32% |
| Combined | BiLSTM | ~96.60% |

---

## Troubleshooting

**"Module not found"**
```bash
pip install -r requirements.txt
```

**"GEMINI_API_KEY not found"**
→ Create `.env` with API key (optional, system still works without it)

**"Port 7860 already in use"**
```python
demo.launch(server_port=7861)
```

**"API rate limit exceeded"**
→ Wait a few minutes, Gemini has rate limits

---

## What's New

✨ **LLM Integration**
- Gemini-powered fault explanations
- Root cause analysis
- Counterfactual what-if scenarios

✨ **Professional UI**
- Clean dashboard with tabs
- Signal visualization
- Batch analysis
- Confidence scoring

✨ **Backward Compatible**
- Original pipeline still works
- No breaking changes
- Optional LLM features

---

## Key URLs

- **Dashboard:** http://localhost:7860
- **Get Gemini API Key:** https://makersuite.google.com/app/apikeys
- **Gradio Docs:** https://gradio.app

---

## Quick Commands

```bash
# Start dashboard
python gradio_app.py

# Run example with LLM
python llm_integration_example.py data/Power_wire.csv "Power Wire"

# Original pipeline (still works)
python main.py --mode pipeline

# Install all dependencies
pip install -r requirements.txt
```

---

## System Status Indicators

✅ **With Gemini API Key:**
- Predictions: YES
- Visualizations: YES
- AI Explanations: YES
- Counterfactual Analysis: YES

⚠️ **Without API Key:**
- Predictions: YES
- Visualizations: YES
- AI Explanations: NO (shows fallback message)
- Counterfactual Analysis: NO

---

That's it! 🎉 You're ready to go.

Start with:
```bash
python gradio_app.py
```
