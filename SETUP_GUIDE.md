# AutoCausal-CAN: AI-Powered Fault Detection System

Professional ML + LLM system for automotive CAN bus fault detection with AI-generated explanations.

## 🎯 Features

- **Deep Learning Models**
  - LSTM for Power Wire & Spark Plug datasets (~99% accuracy)
  - BiLSTM for combined dataset analysis (~96% accuracy)
  - Paper-aligned architectures and training configuration

- **AI-Powered Explanations**
  - Google Gemini LLM integration for interpretable fault analysis
  - Root cause analysis and signal pattern explanation
  - Counterfactual what-if reasoning
  - Actionable recommendations

- **Professional Dashboard**
  - Clean, modern Gradio UI with tabbed interface
  - Real-time signal visualization
  - Batch dataset analysis
  - Confidence scoring

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone or navigate to project
cd /home/ashwin/AutoCausal

# Create virtual environment (if needed)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Gemini API (Optional but recommended)

Get your free Gemini API key:
1. Visit: https://makersuite.google.com/app/apikeys
2. Create a new API key
3. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
4. Add your API key:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

### 3. Run the Dashboard

```bash
# Launch interactive dashboard
python -m gradio gradio_app.py

# Or direct launch
python gradio_app.py
```

Then open: http://localhost:7860

### 4. Use the Dashboard

**Prediction Tab:**
- Upload your CSV file
- Select dataset type (Power Wire, Spark Plug, or Combined)
- Choose a sample or analyze all samples
- View prediction and confidence score

**AI Explanation Tab:**
- Get AI-powered fault analysis (if Gemini API key configured)
- Includes root cause, signal patterns, and recommendations

**Counterfactual Insights Tab:**
- What-if analysis
- Recovery pathways
- Early warning indicators

## 📚 Project Structure

```
AutoCausal/
├── data/
│   ├── Power_wire.csv          # Power Wire dataset (2491 rows)
│   └── Spark_plug.csv          # Spark Plug dataset (1500 rows)
├── llm/
│   ├── __init__.py
│   ├── gemini_client.py         # Gemini API integration
│   └── explanation.py           # Fault explanation generation
├── models.py                     # LSTM & BiLSTM architectures
├── data_utils.py                # Data preprocessing & sequences
├── config.py                     # Configuration constants
├── main.py                       # Original ML pipeline
├── gradio_app.py                # Professional dashboard
├── llm_integration_example.py   # Integration example
├── requirements.txt              # Python dependencies
├── .env.example                 # Environment template
└── README.md                    # This file
```

## 🔧 API Configuration

### Without Gemini API Key
The system works without an API key, but AI explanations will be disabled:
```
⚠️ AI Explanations Disabled (set GEMINI_API_KEY in .env)
```

### With Gemini API Key
Get full AI-powered explanations:
```
✅ AI Explanations Enabled
```

## 📖 Usage Examples

### Load CSV and Predict

```python
from data_utils import load_and_preprocess_data
from models import LSTMClassifier

# Load data
df, scaler, X, y, X_train, X_test, y_train, y_test = \
    load_and_preprocess_data("data/Power_wire.csv")

# Create model
model = LSTMClassifier(
    input_shape=(X.shape[1], X.shape[2]),
    bidirectional=False  # LSTM for individual datasets
)

# Train
model.fit(X_train, y_train, epochs=10)

# Predict
predictions = model.predict(X_test)
accuracy = model.score(X_test, y_test)
```

### Generate AI Explanations

```python
from llm.explanation import explain_fault, create_signal_summary
from llm.gemini_client import initialize_gemini

# Initialize Gemini
initialize_gemini()

# Create signal summary
signal_summary = create_signal_summary(X_test[0])

# Generate explanation
explanation = explain_fault(
    prediction=predictions[0],
    signal_summary=signal_summary,
    confidence=0.95
)

print(explanation)
```

### Use the Integration Example

```bash
python llm_integration_example.py data/Power_wire.csv "Power Wire"
```

## 📊 Model Architecture

### LSTM (Power Wire & Spark Plug)
```
LSTM(64 units)
  ↓
Dropout(0.2)
  ↓
Dense(32, relu)
  ↓
Dense(1, sigmoid)
```

### BiLSTM (Combined Dataset)
```
Bidirectional LSTM(128, return_sequences=True)
  ↓
Bidirectional LSTM(64)
  ↓
Dropout(0.2)
  ↓
Dense(32, relu)
  ↓
Dense(1, sigmoid)
```

## 🎯 Expected Performance

| Dataset | Model | Accuracy | Epochs |
|---------|-------|----------|--------|
| Power Wire | LSTM | ~99.39% | 10 |
| Spark Plug | LSTM | ~99.32% | 5 |
| Combined | BiLSTM | ~96.60% | 60 |

## ⚙️ Training Configuration

- **Optimizer:** Adam (lr=1e-3)
- **Loss:** Binary Crossentropy
- **Batch Size:** 32
- **Validation Split:** 0.2
- **EarlyStopping:** patience=3, monitor=val_loss

## 🛠️ Troubleshooting

### Gemini API Error
```
⚠️ GEMINI_API_KEY not found in .env file
```
**Solution:** Create `.env` file with your API key

### Model Loading Error
```
Error loading model
```
**Solution:** Ensure CSV files exist in `data/` folder

### Out of Memory
Reduce batch size in training:
```python
model.fit(X_train, y_train, batch_size=16)
```

## 📝 Configuration

Edit `config.py` to customize:
```python
WINDOW_SIZE = 20            # Sliding window size
BATCH_SIZE = 32             # Training batch size
LEARNING_RATE = 1e-3        # Adam optimizer learning rate
TEST_SIZE = 0.2             # Test/train split
```

## 🔗 Integration Points

### In Your Code

```python
# Initialize LLM
from llm.gemini_client import initialize_gemini
initialize_gemini()

# After prediction
from llm.explanation import explain_fault
explanation = explain_fault(prediction, signal_summary)

# Launch dashboard
from gradio_app import launch_app
launch_app(share=False)
```

## 📄 Research Paper Alignment

This implementation strictly follows the paper specifications:

✅ Window size = 20, step size = 1  
✅ Label alignment: y[i] = label[i + window_size - 1]  
✅ LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)  
✅ BiLSTM(128→64) with Dropout after second layer  
✅ Power Wire: 10 epochs, Spark Plug: 5 epochs, Combined: 60 epochs  

## 🚀 Deployment

### Local Development
```bash
python gradio_app.py
```

### With Public Link
```python
from gradio_app import launch_app
launch_app(share=True)  # Creates public link
```

### Docker (Optional)
Create a `Dockerfile` for containerized deployment:
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "gradio_app.py"]
```

## 📚 Additional Resources

- [Gradio Documentation](https://gradio.app)
- [Google Gemini API](https://ai.google.dev)
- [TensorFlow/Keras Docs](https://tensorflow.org)
- [Scikit-Learn Documentation](https://scikit-learn.org)

## 📄 License

Research project implementation

## 🙏 Acknowledgments

Paper authors and dataset providers
