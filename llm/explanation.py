"""
Fault Explanation Module
Uses Gemini LLM to provide interpretable explanations for fault predictions
"""

from .gemini_client import generate_response_with_safety
import numpy as np


def explain_fault(prediction, signal_summary, confidence=None):
    """
    Generate AI-powered explanation for fault prediction
    
    Args:
        prediction (int): 0 = Normal, 1 = Fault
        signal_summary (str): Summary of signal statistics/patterns
        confidence (float): Model confidence score (0-1)
        
    Returns:
        str: AI-generated explanation including cause, patterns, and recommendations
    """
    
    fault_status = "FAULT DETECTED 🔴" if prediction == 1 else "NO FAULT DETECTED 🟢"
    confidence_str = f"{confidence*100:.2f}%" if confidence is not None else "Unknown"
    
    prompt = f"""
You are an expert automotive CAN (Controller Area Network) fault diagnostic AI.

PREDICTION RESULT:
- Status: {fault_status}
- Confidence: {confidence_str}

SIGNAL ANALYSIS:
{signal_summary}

TASK:
Provide a concise, technical but understandable explanation that includes:

1. **Root Cause Analysis**: What likely caused this fault (if detected)? What signal patterns indicate normal vs. faulty operation?

2. **Signal Interpretation**: Explain the observed signal behavior. What do the patterns tell us about the system state?

3. **Counterfactual Reasoning**: If this is a fault, what would a normal signal look like? What changes in the data would reverse this prediction?

4. **Actionable Recommendations**: 
   - For FAULT: What immediate actions should technicians take?
   - For NORMAL: What preventive measures could maintain this state?

5. **Confidence Assessment**: Why is the model { 'highly confident' if confidence and confidence > 0.95 else 'moderately confident' if confidence and confidence > 0.7 else 'somewhat uncertain' } in this prediction?

Keep the explanation clear, structured, and technical. Use CAN bus automotive terminology where appropriate.
Format your response in markdown for readability.
"""
    
    response = generate_response_with_safety(prompt)
    return response


def explain_fault_batch(predictions, signal_summaries, confidences=None):
    """
    Generate explanations for multiple predictions
    
    Args:
        predictions (list): List of predictions (0 or 1)
        signal_summaries (list): List of signal summaries
        confidences (list): List of confidence scores
        
    Returns:
        list: List of explanations
    """
    explanations = []
    
    for i, pred in enumerate(predictions):
        summary = signal_summaries[i] if i < len(signal_summaries) else ""
        conf = confidences[i] if confidences and i < len(confidences) else None
        
        explanation = explain_fault(pred, summary, conf)
        explanations.append(explanation)
    
    return explanations


def create_signal_summary(signal_data):
    """
    Create a summary of signal statistics for LLM context
    
    Args:
        signal_data (np.ndarray): Shape (20, features) - windowed signal data
        
    Returns:
        str: Formatted summary of signal statistics
    """
    if isinstance(signal_data, np.ndarray):
        mean_val = np.mean(signal_data)
        std_val = np.std(signal_data)
        max_val = np.max(signal_data)
        min_val = np.min(signal_data)
        range_val = max_val - min_val
        
        # Detect anomalies (values beyond 2 sigma)
        anomaly_count = np.sum(np.abs(signal_data - mean_val) > 2 * std_val)
        
        summary = f"""
**Signal Statistics:**
- Mean: {mean_val:.4f}
- Std Dev: {std_val:.4f}
- Max: {max_val:.4f}
- Min: {min_val:.4f}
- Range: {range_val:.4f}
- Data Points: {signal_data.size}
- Anomalies (2σ outliers): {anomaly_count}
- Trend: {'Increasing' if signal_data[-1] > signal_data[0] else 'Decreasing' if signal_data[-1] < signal_data[0] else 'Stable'}
"""
        return summary
    else:
        return "Signal data unavailable"


def generate_counterfactual_insight(original_signal, fault_prediction):
    """
    Generate what-if counterfactual reasoning
    
    Args:
        original_signal (np.ndarray): Original signal window
        fault_prediction (int): Model prediction (0 or 1)
        
    Returns:
        str: Counterfactual insight text
    """
    
    if fault_prediction == 1:
        prompt = f"""
Given a faulty automotive CAN signal with these characteristics:
- Mean: {np.mean(original_signal):.4f}
- Std Dev: {np.std(original_signal):.4f}
- Range: {np.max(original_signal) - np.min(original_signal):.4f}

COUNTERFACTUAL QUESTION: What would need to change in this signal data for the fault to be resolved (i.e., become normal)?

Provide a brief, practical answer highlighting:
1. Key parameters that would need to change
2. Magnitude of change required
3. Timeline for recovery
Keep it to 2-3 sentences, technical but understandable.
"""
    else:
        prompt = f"""
Given a normal automotive CAN signal with these characteristics:
- Mean: {np.mean(original_signal):.4f}
- Std Dev: {np.std(original_signal):.4f}
- Range: {np.max(original_signal) - np.min(original_signal):.4f}

COUNTERFACTUAL QUESTION: What changes in this signal would indicate an emerging fault?

Provide a brief answer highlighting:
1. Threshold changes to monitor
2. Signal patterns to watch for
3. Early warning indicators
Keep it to 2-3 sentences, technical but understandable.
"""
    
    response = generate_response_with_safety(prompt)
    return response
