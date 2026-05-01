# 🚗 AutoCausal-CAN: Generative Counterfactual Modeling of Automotive CAN Bus Faults

Generative Counterfactual Modeling of Intermittent Fault Cascades in Automotive CAN Bus Systems

## 📋 Project Overview

This is a refactored, modular version of the AutoCausal-CAN project that focuses on:
- **Fault Detection**: Binary LSTM/MLP classifiers for identifying CAN bus faults
- **Generative Modeling**: Synthetic signal generation using simple generative models
- **Counterfactual Analysis**: What-if scenarios for understanding fault dynamics
- **Interactive Dashboard**: Gradio-based UI for exploring generated signals

## 🎯 Quick Start

### 1. Setup Virtual Environment

The project comes with a virtual environment already set up. To use it:

```bash
cd /home/ashwin/AutoCausal
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Run Demo Mode (Recommended First Step)

```bash
python main.py --mode demo
```

This creates a synthetic dataset, trains a classifier, generates signals, and creates visualizations in the `output/` folder.

### 3. Launch Interactive Dashboard

```bash
python main.py --mode dashboard
```

Or include it as part of demo:
```bash
python main.py --mode demo
# When prompted, type 'y' to launch the Gradio app
```

### 4. Run Full Pipeline with Real Data

```bash
python main.py --mode pipeline --data1 path/to/dataset1.csv --data2 path/to/dataset2.csv
```

## 📁 Project Structure

```
AutoCausal/
├── main.py                 # Entry point and orchestration
├── config.py              # Configuration and constants
├── data_utils.py          # Data loading and preprocessing
├── models.py              # ML classifiers and generators
├── counterfactuals.py     # Fault transformation functions
├── evaluation.py          # Metrics and evaluation
├── visualization.py       # Plotting utilities
├── gradio_app.py          # Interactive dashboard
├── requirements.txt       # Python dependencies
├── venv/                  # Virtual environment
└── output/                # Generated visualizations (created at runtime)
```

## 🔧 Module Descriptions

### `main.py`
Entry point for the application. Provides three modes:
- **demo**: Uses synthetic data for quick testing
- **pipeline**: Processes real CSV datasets
- **dashboard**: Launches interactive Gradio app

### `config.py`
Centralized configuration file for:
- Model hyperparameters (LSTM units, dropout, etc.)
- Training settings (epochs, batch size, learning rate)
- Data parameters (window size, test split ratio)
- Paths and directories

### `data_utils.py`
Data handling functions:
- `create_sequences()`: Generate time-series windows
- `load_and_preprocess_data()`: Load CSV and normalize data
- `combine_datasets()`: Merge multiple datasets on common features
- `get_common_features()`: Find overlapping columns

### `models.py`
Machine learning models:
- `SimpleClassifier`: MLP-based fault detector
- `SimpleGenerator`: Generative model for synthetic signals
- `train_classifier()`: Training loop
- `evaluate_classifier()`: Model evaluation
- `generate_signals()`: Generate new signals

### `counterfactuals.py`
Fault manipulation functions for what-if analysis:
- `reduce_intensity()`: Milder fault scenario
- `increase_intensity()`: Severe fault scenario
- `shorten_signal()`: Early fault recovery
- `add_noise()`: Measurement noise simulation
- `delay_onset()`: Delayed fault start
- `get_all_counterfactuals()`: Generate all scenarios

### `evaluation.py`
Metrics and analysis:
- `dtw_distance()`: Dynamic Time Warping distance (simplified)
- `evaluate_generation()`: Compare real vs generated signals
- `compute_counterfactual_metrics()`: Analyze counterfactual scenarios
- `print_metrics()`: Formatted output

### `visualization.py`
Plotting and charting:
- `plot_sample_signal()`: Time series visualization
- `plot_fault_timeline()`: Fault occurrence over time
- `plot_training_history()`: Model training curves
- `plot_generated_signals()`: Generated signal comparison
- `plot_latent_space()`: 2D latent space projection
- And many more...

### `gradio_app.py`
Interactive web interface:
- `generate_and_visualize()`: Real-time signal generation with interventions
- `create_gradio_app()`: Build Gradio interface
- `launch_app()`: Start web server

## 💾 Data Format

Expected CSV format:
- Rows: Time steps
- Columns: Signal features + `Fault_Status` (0=Normal, 1=Fault)
- First row: Header with column names

Example:
```
Signal_1,Signal_2,Signal_3,...,Signal_N,Fault_Status
0.5,0.3,0.8,...,0.2,0
0.51,0.31,0.79,...,0.21,0
1.2,1.5,0.5,...,1.1,1
...
```

## 📊 Interactive Dashboard Features

The Gradio dashboard allows you to:
1. **Select Signal Type**: Normal or Fault
2. **Control Fault Intensity**: Scale the signal amplitude (0.1 - 2.5×)
3. **Early Recovery**: Simulate fault resolution at specific timesteps
4. **Add Sensor Noise**: Introduce measurement noise (0 - 0.15 std dev)
5. **Generate Multiple**: Create 1-8 signal samples
6. **View DTW Metrics**: Compare counterfactual similarity

## 🚀 Advanced Usage

### Custom Configuration
Edit `config.py` to adjust:
```python
WINDOW_SIZE = 20          # Time window for sequences
LATENT_DIM = 32          # Generative model dimension
LSTM_EPOCHS = 10         # Training epochs
BATCH_SIZE = 32          # Batch size
```

### Extend Models
Add new model classes to `models.py`:
```python
class MyCustomModel:
    def __init__(self, ...):
        pass
    
    def fit(self, X_train, y_train):
        pass
```

### Add New Metrics
Extend `evaluation.py`:
```python
def my_metric(real_signals, generated_signals):
    # Your metric calculation
    return result
```

## 📦 Dependencies

All dependencies are in `requirements.txt`:
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **matplotlib**: Visualization
- **scikit-learn**: Machine learning models
- **scipy**: Scientific computing
- **Pillow**: Image processing
- **gradio**: Interactive web UI

Install manually:
```bash
pip install -r requirements.txt
```

## 🔍 Troubleshooting

### Virtual environment not activating
```bash
# Create a new venv if needed
python3 -m venv venv
source venv/bin/activate  # Or: venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### ImportError: No module named 'X'
Install missing package:
```bash
source venv/bin/activate
pip install package_name
```

### Gradio dashboard not accessible
The app runs on `http://127.0.0.1:7860` by default. If using remote server, use `--share` flag:
```bash
python main.py --mode dashboard  # Local
```

## 📈 Example Workflow

1. **Prepare Data**: CSV files with signals and fault labels
2. **Run Pipeline**:
   ```bash
   python main.py --mode pipeline --data1 power_wire.csv --data2 spark_plug.csv
   ```
3. **Explore Dashboard**: Interact with generated signals
4. **Analyze Results**: Check `output/` folder for visualizations
5. **Extend Model**: Modify `models.py` for custom implementations

## 🎓 Educational Use

This project demonstrates:
- Modular code organization
- Data preprocessing pipelines
- Generative modeling basics
- Interactive ML applications
- Counterfactual analysis
- Time-series classification

## 📝 License

[Specify your license here]

## 👥 Contributors

- Developed as a refactored, production-ready version of AutoCausal-CAN

## 💡 Future Enhancements

- [ ] Deep LSTM models with PyTorch/TensorFlow
- [ ] True VAE/CVAE implementation for generative modeling
- [ ] Real-time streaming data support
- [ ] Model persistence and loading
- [ ] Advanced metrics (KL divergence, Wasserstein distance)
- [ ] Multi-class fault classification
- [ ] Attention mechanisms for interpretability
- [ ] API endpoint for model serving

## 📞 Support

For issues or questions:
1. Check `output/` folder for generated visualizations
2. Review `config.py` for parameter adjustments
3. Inspect error messages in terminal output
4. Verify data format matches expectations

---

**Happy fault detection and signal generation! 🚀**
