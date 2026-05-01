"""
signal_generator.py
===================
Enhanced signal generation with CVAE support.
Provides methods to generate synthetic fault/normal CAN signals
or use CVAE-based generation for realistic synthetic scenarios.
"""

import numpy as np
import config
from signal_builder import build_sequence, NUM_FEATURES


def generate_cvae_signal(cvae_model, num_samples=1, condition=1, return_all=False):
    """
    Generate signals using pretrained CVAE model.
    
    Args:
        cvae_model: Trained CVAE instance (from models.CVAE)
        num_samples: Number of sequences to generate
        condition: 0 (Normal) or 1 (Fault)
        return_all: If True, return all samples; else return first sample
        
    Returns:
        np.ndarray of shape (T, F) or (num_samples, T, F)
    """
    try:
        if hasattr(cvae_model, 'generate'):
            # Generate from decoder
            generated = cvae_model.generate(num_samples, condition=condition)
            generated = np.clip(generated, 0.0, 1.0)  # Clip to valid range
            
            if return_all:
                return generated
            else:
                return generated[0]  # (T, F)
        else:
            # Fallback if no generate method
            return None
    except Exception as e:
        print(f"⚠️ CVAE generation failed: {e}")
        return None


def generate_synthetic_normal(seed=None):
    """
    Generate a synthetic NORMAL CAN signal by sampling
    from the typical operating range.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Normal operation: moderate values, low noise, high stability
    voltage = np.random.uniform(0.45, 0.55)
    current = np.random.uniform(0.30, 0.50)
    noise = np.random.uniform(0.01, 0.08)
    stability = np.random.uniform(0.80, 0.95)
    
    seq = build_sequence(voltage, current, noise, stability)
    return seq[0]  # (T, F)


def generate_synthetic_fault(seed=None):
    """
    Generate a synthetic FAULT CAN signal by including
    fault indicators: high noise, low stability, abnormal values.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Fault conditions: extreme values, high noise, low stability
    fault_type = np.random.choice(['overvoltage', 'undervoltage', 'instability', 'noise'])
    
    if fault_type == 'overvoltage':
        voltage = np.random.uniform(0.80, 0.98)
        current = np.random.uniform(0.40, 0.65)
        noise = np.random.uniform(0.15, 0.35)
        stability = np.random.uniform(0.30, 0.60)
    elif fault_type == 'undervoltage':
        voltage = np.random.uniform(0.05, 0.25)
        current = np.random.uniform(0.50, 0.80)
        noise = np.random.uniform(0.20, 0.40)
        stability = np.random.uniform(0.25, 0.55)
    elif fault_type == 'instability':
        voltage = np.random.uniform(0.35, 0.65)
        current = np.random.uniform(0.35, 0.70)
        noise = np.random.uniform(0.25, 0.50)
        stability = np.random.uniform(0.10, 0.40)
    else:  # noise
        voltage = np.random.uniform(0.40, 0.60)
        current = np.random.uniform(0.30, 0.65)
        noise = np.random.uniform(0.50, 0.90)
        stability = np.random.uniform(0.40, 0.70)
    
    seq = build_sequence(voltage, current, noise, stability)
    return seq[0]  # (T, F)


def apply_counterfactual_transformation(signal, transformation='reduce_intensity', **kwargs):
    """
    Apply counterfactual transformation to a signal.
    
    Args:
        signal: np.ndarray of shape (T, F)
        transformation: Name of transformation
        **kwargs: Parameters for the transformation
        
    Returns:
        Transformed signal np.ndarray of shape (T, F)
    """
    from counterfactuals import (
        reduce_intensity, increase_intensity, shorten_signal,
        add_noise, delay_onset
    )
    
    transformations = {
        'reduce_intensity': lambda s: reduce_intensity(s, factor=kwargs.get('factor', 0.5)),
        'increase_intensity': lambda s: increase_intensity(s, factor=kwargs.get('factor', 1.5)),
        'early_recovery': lambda s: shorten_signal(s, cut=kwargs.get('cut', 5)),
        'delay_onset': lambda s: delay_onset(s, delay=kwargs.get('delay', 5)),
        'add_noise': lambda s: add_noise(s, noise_level=kwargs.get('noise_level', 0.03)),
    }
    
    if transformation not in transformations:
        return signal.copy()
    
    result = transformations[transformation](signal)
    return np.clip(result, 0.0, 1.0)  # Ensure valid range


def get_signal_metadata(signal):
    """
    Extract statistical metadata from a signal for context in LLM.
    
    Args:
        signal: np.ndarray of shape (T, F)
        
    Returns:
        dict with metadata
    """
    feature_names = ['Voltage', 'Current', 'Noise', 'Stability']
    metadata = {}
    
    for i, name in enumerate(feature_names):
        feat = signal[:, i]
        metadata[name] = {
            'mean': float(np.mean(feat)),
            'std': float(np.std(feat)),
            'min': float(np.min(feat)),
            'max': float(np.max(feat)),
            'range': float(np.max(feat) - np.min(feat)),
        }
    
    return metadata
