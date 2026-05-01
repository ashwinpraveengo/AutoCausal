"""
Integration example for using LLM explanations with the AutoCausal-CAN pipeline
Shows how to extend the ML pipeline with Gemini-based explanations
"""

import numpy as np
from data_utils import load_and_preprocess_data
from models import LSTMClassifier
from llm.explanation import explain_fault, create_signal_summary, generate_counterfactual_insight
from llm.gemini_client import initialize_gemini
import config


def predict_and_explain(file_path, dataset_name="Power Wire", bidirectional=False):
    """
    Complete pipeline: predict → explain → generate insights
    
    Args:
        file_path (str): Path to CSV
        dataset_name (str): Dataset name
        bidirectional (bool): Use BiLSTM for combined dataset
    """
    
    print(f"\n🚀 AutoCausal-CAN with AI Explanation")
    print(f"📊 Dataset: {dataset_name}")
    print("=" * 60)
    
    # Initialize LLM
    llm_ready = initialize_gemini()
    
    # Load and preprocess data
    print("\n📥 Loading and preprocessing data...")
    df, scaler, X, y, X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path)
    
    # Build and train model
    print(f"\n🤖 Building {'BiLSTM' if bidirectional else 'LSTM'} model...")
    model = LSTMClassifier(
        input_shape=(X.shape[1], X.shape[2]),
        bidirectional=bidirectional
    )
    
    # Determine epochs based on dataset
    if dataset_name == "Spark Plug":
        epochs = 5
    elif dataset_name == "Combined":
        epochs = 60
    else:  # Power Wire
        epochs = 10
    
    print(f"⏱️  Training for {epochs} epochs...")
    model.fit(X_train, y_train, epochs=epochs)
    
    # Evaluate
    acc_train = model.score(X_train, y_train)
    acc_test = model.score(X_test, y_test)
    print(f"\n📈 Training Accuracy: {acc_train*100:.2f}%")
    print(f"📈 Test Accuracy: {acc_test*100:.2f}%")
    
    # Make predictions
    print("\n🔮 Making predictions...")
    predictions = model.predict(X)
    raw_probs = model.model.predict(X, verbose=0)
    confidences = np.maximum(raw_probs.flatten(), 1 - raw_probs.flatten())
    
    # Analyze a few samples with AI explanations
    if llm_ready:
        print("\n" + "=" * 60)
        print("🤖 AI-POWERED FAULT ANALYSIS")
        print("=" * 60)
        
        # Select samples to analyze (first fault and first normal)
        fault_indices = np.where(predictions == 1)[0]
        normal_indices = np.where(predictions == 0)[0]
        
        samples_to_analyze = []
        if len(fault_indices) > 0:
            samples_to_analyze.append(("FAULT", fault_indices[0]))
        if len(normal_indices) > 0:
            samples_to_analyze.append(("NORMAL", normal_indices[0]))
        
        for label, idx in samples_to_analyze:
            print(f"\n{'='*60}")
            print(f"Analysis: {label} Sample (Index {idx})")
            print(f"Confidence: {confidences[idx]*100:.2f}%")
            print(f"{'='*60}")
            
            # Get signal summary
            signal = X[idx]
            signal_summary = create_signal_summary(signal)
            
            # Generate explanation
            explanation = explain_fault(predictions[idx], signal_summary, confidences[idx])
            print(f"\n📖 EXPLANATION:\n{explanation}")
            
            # Generate counterfactual insight
            counterfactual = generate_counterfactual_insight(signal, predictions[idx])
            print(f"\n🔄 COUNTERFACTUAL INSIGHT:\n{counterfactual}")
    
    else:
        print("\n⚠️  LLM explanations are disabled. Set GEMINI_API_KEY in .env to enable.")
    
    print("\n" + "=" * 60)
    print("✅ Pipeline Complete")
    print("=" * 60)
    
    return model, predictions, confidences


def batch_predict_with_explanations(file_path, dataset_name="Power Wire", sample_limit=5):
    """
    Batch predict and provide sample explanations
    
    Args:
        file_path (str): Path to CSV
        dataset_name (str): Dataset name
        sample_limit (int): Number of samples to explain
    """
    
    model, predictions, confidences = predict_and_explain(file_path, dataset_name)
    
    # Generate summary
    print(f"\n📊 Dataset Summary")
    print(f"{'='*60}")
    
    fault_count = np.sum(predictions)
    normal_count = len(predictions) - fault_count
    
    print(f"🔴 Faults detected: {fault_count} ({fault_count/len(predictions)*100:.1f}%)")
    print(f"🟢 Normal samples: {normal_count} ({normal_count/len(predictions)*100:.1f}%)")
    print(f"📈 Average confidence: {np.mean(confidences)*100:.2f}%")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        dataset_name = sys.argv[2] if len(sys.argv) > 2 else "Power Wire"
    else:
        file_path = "data/Power_wire.csv"
        dataset_name = "Power Wire"
    
    predict_and_explain(file_path, dataset_name, bidirectional=False)
