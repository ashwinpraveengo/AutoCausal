"""
AutoCausal-CAN: Generative Counterfactual Modeling of Automotive CAN Bus Faults
Main entry point for the application
"""

import os
import sys
import numpy as np
import argparse

import config
from data_utils import load_and_preprocess_data, combine_datasets, get_common_features
from models import LSTMClassifier, CVAE
from visualization import create_output_dir
from gradio_app import launch_app


# =========================
# FULL PIPELINE
# =========================
def full_pipeline(data_path_1, data_path_2=None):
    print("🚀 AutoCausal-CAN — Full Pipeline")
    print("=" * 60)

    # =====================
    # LOAD DATASET 1
    # =====================
    print("\n📥 Loading Dataset 1 (Power Wire)...")
    df1, scaler1, X1, y1, X1_train, X1_test, y1_train, y1_test = \
        load_and_preprocess_data(data_path_1)

    # =====================
    # TRAIN MODEL 1
    # =====================
    print("\n🤖 Training Classifier (Dataset 1 - Power Wire, 10 epochs)...")

    model1 = LSTMClassifier(
        input_shape=(X1.shape[1], X1.shape[2]),
        bidirectional=False
    )

    model1.fit(X1_train, y1_train, epochs=10)

    acc1 = model1.score(X1_test, y1_test)
    print(f"\n✅ Classifier Test Accuracy (Dataset 1): {acc1:.4f} ({acc1*100:.2f}%)")

    # =====================
    # LOAD DATASET 2
    # =====================
    if data_path_2:
        print("\n📥 Loading Dataset 2...")
        df2, scaler2, X2, y2, X2_train, X2_test, y2_train, y2_test = \
            load_and_preprocess_data(data_path_2)

        # =====================
        # TRAIN MODEL 2 (Spark Plug, 5 epochs)
        # =====================
        print("\n🤖 Training Classifier (Dataset 2 - Spark Plug, 5 epochs)...")

        model2 = LSTMClassifier(
            input_shape=(X2.shape[1], X2.shape[2]),
            bidirectional=False
        )

        model2.fit(X2_train, y2_train, epochs=5)

        acc2 = model2.score(X2_test, y2_test)
        print(f"\n✅ Classifier Test Accuracy (Dataset 2): {acc2:.4f} ({acc2*100:.2f}%)")

        # =====================
        # COMBINE DATASETS
        # =====================
        print("\n🔗 Combining datasets (using ONLY common features)...")
        common_cols = get_common_features(df1, df2)

        df_combined, X_combined, y_combined, Xc_train, Xc_test, yc_train, yc_test = \
            combine_datasets(df1, df2, common_cols)

        # =====================
        # TRAIN COMBINED MODEL (BiLSTM, 60 epochs)
        # =====================
        print("\n🤖 Training Classifier (Combined Dataset - BiLSTM, 60 epochs)...")

        model_combined = LSTMClassifier(
            input_shape=(X_combined.shape[1], X_combined.shape[2]),
            bidirectional=True   # BiLSTM for combined
        )

        model_combined.fit(Xc_train, yc_train, epochs=60)

        acc_c = model_combined.score(Xc_test, yc_test)
        print(f"\n✅ Classifier Test Accuracy (Combined): {acc_c:.4f} ({acc_c*100:.2f}%)")

    # =====================
    # SUMMARY
    # =====================
    print("\n" + "="*60)
    print("📋 Pipeline Results Summary:")
    print(f"  Power Wire (LSTM, 10 epochs): {acc1*100:.2f}%")

    if data_path_2:
        print(f"  Spark Plug (LSTM, 5 epochs): {acc2*100:.2f}%")
        print(f"  Combined (BiLSTM, 60 epochs): {acc_c*100:.2f}%")

    print("="*60)

    # =====================
    # LAUNCH DASHBOARD
    # =====================
    print("\n🎨 Launching interactive dashboard...")
    launch_app(share=False)


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--mode',
        type=str,
        choices=['pipeline'],
        default='pipeline'
    )

    parser.add_argument('--data1', type=str, default=config.DATASET_PATH_1)
    parser.add_argument('--data2', type=str, default=config.DATASET_PATH_2)

    args = parser.parse_args()

    create_output_dir()

    if args.mode == 'pipeline':
        if not os.path.exists(args.data1):
            print(f"❌ Dataset 1 not found: {args.data1}")
            sys.exit(1)

        data2_exists = args.data2 and os.path.exists(args.data2)

        full_pipeline(args.data1, args.data2 if data2_exists else None)


if __name__ == '__main__':
    main()