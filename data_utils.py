"""
Data loading and preprocessing utilities for AutoCausal-CAN
FINAL FIXED VERSION (paper-aligned)
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import config

warnings.filterwarnings('ignore')


# =========================
# CREATE SEQUENCES
# =========================
def create_sequences(data, window_size):
    X = []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
    return np.array(X)


# =========================
# LOAD + PREPROCESS
# =========================
def load_and_preprocess_data(data):

    # Load
    if isinstance(data, str):
        df = pd.read_csv(data)
    else:
        df = data.copy()

    print("\nDataset Loaded ✅")
    print(f"Shape: {df.shape}")

    # Clean
    df.ffill(inplace=True)
    df.fillna(0, inplace=True)

    # =========================
    # 🔥 IMPORTANT CHANGE
    # Scale FULL dataframe (matches paper behavior)
    # =========================
    scaler = MinMaxScaler()
    scaled_full = scaler.fit_transform(df)

    # Separate labels AFTER scaling
    labels = df["Fault_Status"].values

    print("Data Normalized ✅")

    # =========================
    # SEQUENCE CREATION
    # =========================
    X = create_sequences(scaled_full, config.WINDOW_SIZE)

    # =========================
    # 🔥 CORRECT LABEL ALIGNMENT
    # =========================
    y = labels[config.WINDOW_SIZE:]

    # Ensure same length
    X = X[:len(y)]

    print(f"Sequences shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Class Distribution — Normal: {(y==0).sum()}, Fault: {(y==1).sum()}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

    return df, scaler, X, y, X_train, X_test, y_train, y_test


# =========================
# COMBINE DATASETS
# =========================
def get_common_features(df1, df2):
    common_cols = sorted(set(df1.columns).intersection(set(df2.columns)))
    return common_cols


def combine_datasets(df1, df2, common_cols):

    df_combined = pd.concat(
        [df1[common_cols], df2[common_cols]],
        ignore_index=True
    )

    df_combined.ffill(inplace=True)
    df_combined.fillna(0, inplace=True)

    scaler = MinMaxScaler()
    scaled_full = scaler.fit_transform(df_combined)

    labels = df_combined["Fault_Status"].values

    # Sequences
    X = create_sequences(scaled_full, config.WINDOW_SIZE)

    # Correct alignment
    y = labels[config.WINDOW_SIZE:]

    X = X[:len(y)]

    print(f"\nCombined Dataset Shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    return df_combined, X, y, X_train, X_test, y_train, y_test