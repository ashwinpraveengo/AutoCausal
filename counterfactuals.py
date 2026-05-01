"""
Counterfactual transformation functions for CAN signal analysis
"""

import numpy as np


def reduce_intensity(signal, factor=0.5):
    """
    What if the fault was less severe?
    
    Args:
        signal: Input signal array
        factor: Intensity reduction factor (< 1.0)
        
    Returns:
        Modified signal with reduced intensity
    """
    return signal * factor


def increase_intensity(signal, factor=1.5):
    """
    What if the fault was more severe?
    
    Args:
        signal: Input signal array
        factor: Intensity increase factor (> 1.0)
        
    Returns:
        Modified signal with increased intensity
    """
    return signal * factor


def shorten_signal(signal, cut=5):
    """
    What if the fault was resolved early (at timestep `cut`)?
    
    Args:
        signal: Input signal array
        cut: Timestep at which to cut the signal
        
    Returns:
        Modified signal with early recovery
    """
    new_signal = signal.copy()
    new_signal[cut:] = signal[cut]  # flatten after early recovery
    return new_signal


def add_noise(signal, noise_level=0.02):
    """
    What if measurement noise was introduced?
    
    Args:
        signal: Input signal array
        noise_level: Standard deviation of Gaussian noise
        
    Returns:
        Noisy signal
    """
    return signal + np.random.normal(0, noise_level, size=signal.shape)


def delay_onset(signal, delay=5):
    """
    What if the fault started later?
    
    Args:
        signal: Input signal array
        delay: Number of timesteps to delay
        
    Returns:
        Modified signal with delayed onset
    """
    new_signal = np.full_like(signal, signal[0])
    new_signal[delay:] = signal[:len(signal)-delay]
    return new_signal


def get_all_counterfactuals(signal):
    """
    Generate all standard counterfactual scenarios for a signal.
    
    Args:
        signal: Input signal array
        
    Returns:
        Dictionary of counterfactual scenarios
    """
    counterfactuals = {
        'Original Fault': signal,
        'Reduced (×0.5)': reduce_intensity(signal, 0.5),
        'Increased (×1.5)': increase_intensity(signal, 1.5),
        'Early Recovery @t=5': shorten_signal(signal.copy(), cut=5),
        'Delayed Onset': delay_onset(signal),
        'With Noise': add_noise(signal, 0.03),
    }
    return counterfactuals
