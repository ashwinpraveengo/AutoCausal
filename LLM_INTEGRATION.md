# AutoCausal-CAN LLM Integration Guide

## ✨ What's New

This document summarizes the enhancements made to AutoCausal-CAN with LLM (Gemini) integration and a professional Gradio UI.

---

## 📦 New Components Added

### 1. **LLM Module** (`llm/` folder)

#### `llm/__init__.py`
Module initialization exposing public interface:
- `initialize_gemini()` - Initialize Gemini API
- `generate_response()` - Generate LLM responses
- `explain_fault()` - Main explanation function

#### `llm/gemini_client.py`
Secure Gemini API integration:
- **`initialize_gemini()`** - Initializes Gemini with API key from `.env`
- **`generate_response(prompt)`** - Generates LLM responses
- **`generate_response_with_safety(prompt)`** - Safe response generation with fallback
- Uses `python-dotenv` to securely load `GEMINI_API_KEY`

#### `llm/explanation.py`
Fault explanation generation:
- **`explain_fault(prediction, signal_summary, confidence)`**
  - Generates AI-powered explanations
  - Includes: root cause, signal patterns, counterfactual reasoning, recommendations
  - Takes into account prediction, signal stats, and confidence score

- **`create_signal_summary(signal_data)`**
  - Computes statistics: mean, std, max, min, range
  - Detects anomalies (2σ outliers)
  - Provides context for LLM

- **`generate_counterfactual_insight(signal, prediction)`**
  - What-if analysis
  - For faults: what changes would resolve it?
  - For normal: what changes would cause a fault?

### 2. **Professional Gradio Dashboard** (`gradio_app.py`)

Completely redesigned UI with:

#### Layout Components
- **Header:** Custom branding with title and description
- **Status Bar:** Shows LLM availability
- **Two-Column Layout:**
  - Left: Input controls (file upload, dataset selector, sample index, buttons)
  - Right: Tabbed results interface

#### Four Main Tabs
1. **🎯 Prediction Results**
   - Prediction output (FAULT/NORMAL)
   - Confidence score
   - Sample information
   - Signal visualization (4-panel feature plots)

2. **🤖 AI Explanation**
   - AI-generated fault analysis
   - Root cause analysis
   - Signal interpretation
   - Recommendations (Powered by Gemini)

3. **🔄 Counterfactual Insights**
   - What-if analysis
   - Recovery pathways
   - Early warning indicators

4. **📊 Dataset Summary**
   - Batch analysis results
   - Fault distribution
   - Confidence metrics
   - Dataset statistics

#### Key Functions
- **`predict_from_file(file_path, dataset_name)`** - Load and predict
- **`analyze_sample(file_path, sample_index, dataset)`** - Single sample analysis
- **`batch_analyze(file_path, dataset_name)`** - Entire dataset analysis
- **`visualize_signal(signal_window, prediction, confidence)`** - 4-panel visualization

---

## 🔧 Configuration & Setup

### Environment Configuration
- **`.env.example`** - Template for configuration
- **`.gitignore`** - Excludes `.env` and sensitive files
- **`requirements.txt`** - Updated with new dependencies

### New Dependencies
```
google-generativeai  # Gemini API client
python-dotenv        # Environment variable management
```

Install with:
```bash
pip install google-generativeai python-dotenv
```

---

## 📚 Integration Example

New file: `llm_integration_example.py`

Shows how to:
1. Initialize Gemini
2. Load and preprocess data
3. Train models (LSTM/BiLSTM)
4. Make predictions
5. Generate AI explanations
6. Analyze counterfactuals

**Usage:**
```bash
python llm_integration_example.py data/Power_wire.csv "Power Wire"
```

---

## 🎯 Usage Patterns

### Pattern 1: Use the Dashboard
```bash
python gradio_app.py
# Opens at http://localhost:7860
```

### Pattern 2: Programmatic Integration
```python
from llm.explanation import explain_fault, create_signal_summary
from llm.gemini_client import initialize_gemini

initialize_gemini()

# After making predictions with your model
signal_summary = create_signal_summary(X_test[0])
explanation = explain_fault(prediction, signal_summary, confidence)
print(explanation)
```

### Pattern 3: Batch Processing
```python
from llm_integration_example import batch_predict_with_explanations

batch_predict_with_explanations("data/Power_wire.csv", "Power Wire", sample_limit=5)
```

---

## ✅ Backward Compatibility

- ✅ **Original pipeline is preserved** - `main.py` still works unchanged
- ✅ **Models are compatible** - LSTM/BiLSTM architectures unchanged
- ✅ **Data processing is stable** - `data_utils.py` works as before
- ✅ **Can be used without LLM** - System gracefully degrades if no API key

---

## 🎨 Design Features

### UI/UX
- Clean, modern theme (Soft theme with blue accent)
- Professional two-column layout
- Tabbed interface for organization
- Responsive design
- Error handling with user-friendly messages

### Visualization
- Multi-feature signal plots (4 features)
- Color-coded predictions (🔴 Red for FAULT, 🟢 Green for NORMAL)
- Confidence scores displayed prominently
- Statistical summaries

### AI Integration
- Secure API key management via `.env`
- Graceful fallback when LLM unavailable
- Context-aware prompts with signal statistics
- Multiple explanation types (root cause, patterns, recommendations)

---

## 📊 System Architecture

```
User
  ↓
Gradio Dashboard
  ├─→ File Upload (CSV)
  ├─→ Preprocessing (data_utils.py)
  ├─→ ML Models (LSTM/BiLSTM)
  ├─→ Predictions
  ├─→ Signal Visualization
  └─→ Gemini LLM (if configured)
        ├─→ Explanations
        ├─→ Root Cause Analysis
        └─→ Counterfactual Insights
```

---

## 🔐 Security Considerations

1. **API Key Protection**
   - Never hardcoded
   - Loaded from `.env` file
   - `.env` is in `.gitignore`

2. **Error Handling**
   - Graceful degradation without API key
   - Clear user feedback
   - No sensitive data in error messages

3. **Input Validation**
   - File upload validation
   - Sample index bounds checking
   - Error catching with informative messages

---

## 🚀 Next Steps

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Gemini API** (Optional)
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY to .env
   ```

3. **Launch Dashboard**
   ```bash
   python gradio_app.py
   ```

4. **Upload Data and Analyze**
   - Use the dashboard UI
   - Or use `llm_integration_example.py`

---

## 📝 File Manifest

### New Files Created
- `llm/__init__.py` - Module initialization
- `llm/gemini_client.py` - Gemini API client (220 lines)
- `llm/explanation.py` - Explanation engine (180 lines)
- `gradio_app.py` - Professional dashboard (rewritten, 400+ lines)
- `llm_integration_example.py` - Integration example (200 lines)
- `.env.example` - Environment template
- `SETUP_GUIDE.md` - Setup and usage guide
- `LLM_INTEGRATION.md` - This file

### Modified Files
- `requirements.txt` - Added google-generativeai, python-dotenv
- `.gitignore` - Secured with .env exclusion

### Unchanged Files (Backward Compatible)
- `main.py` - Original pipeline preserved
- `models.py` - LSTM/BiLSTM models stable
- `data_utils.py` - Data processing stable
- `config.py` - Configuration stable

---

## 🎯 Key Features Summary

| Feature | Status | Notes |
|---------|--------|-------|
| Gemini Integration | ✅ | Optional, with fallback |
| Professional UI | ✅ | Tabbed interface, 4 main tabs |
| Signal Visualization | ✅ | 4-feature plots |
| Batch Analysis | ✅ | Entire dataset processing |
| Counterfactual Analysis | ✅ | AI-powered what-if |
| Backward Compatibility | ✅ | Original system preserved |
| Security | ✅ | .env-based key management |
| Error Handling | ✅ | Graceful degradation |

---

## 📞 Support

For issues or questions:
1. Check `.env` configuration is correct
2. Verify API key is valid at https://makersuite.google.com/app/apikeys
3. Check internet connection for API calls
4. Review error messages in console
5. See SETUP_GUIDE.md for troubleshooting
