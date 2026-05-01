"""
Configuration and constants for AutoCausal-CAN project
"""

# Data configuration
WINDOW_SIZE = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42

# CVAE configuration
LATENT_DIM = 32
NUM_CLASSES = 2  # Normal=0, Fault=1

# Model training configuration
LSTM_UNITS = 64
DROPOUT_RATE = 0.2
DENSE_UNITS = 32
CVAE_EPOCHS = 20
LSTM_EPOCHS = 10
BILSTM_EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# Paths
OUTPUT_DIR = "output/"



DATA_DIR = "data/"

DATASET_PATH_1 = DATA_DIR + "Power_wire.csv"
DATASET_PATH_2 = DATA_DIR + "Spark_plug.csv"
# Evaluation configuration
N_EVALUATION_SAMPLES = 50
NUM_VIZ_SAMPLES = 400

# Gradio configuration
GRADIO_SHARE = False
GRADIO_DEBUG = False
