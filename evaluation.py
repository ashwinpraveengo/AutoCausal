"""
Evaluation metrics for signal analysis
"""

import numpy as np
from scipy.stats import entropy
import config


def dtw_distance(x, y):
    """
    Dynamic Time Warping distance (simplified implementation).
    
    Args:
        x: First signal (1D array)
        y: Second signal (1D array)
        
    Returns:
        DTW distance
    """
    n, m = len(x), len(y)
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0
    
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(x[i-1] - y[j-1])
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j], 
                                         dtw_matrix[i, j-1], 
                                         dtw_matrix[i-1, j-1])
    
    return dtw_matrix[n, m]


def evaluate_generation(real_signals, generated_signals, n_eval=None):
    """
    Compute evaluation metrics between real and generated signal sets.
    Metrics: DTW distance, MAE, Signal Variance Ratio, KL Divergence
    
    Args:
        real_signals: Real signals array of shape (n, window_size, features)
        generated_signals: Generated signals array of same shape
        n_eval: Number of samples to evaluate (default: all)
        
    Returns:
        Dictionary of evaluation metrics
    """
    if n_eval is None:
        n_eval = config.N_EVALUATION_SAMPLES
        
    n = min(n_eval, len(real_signals), len(generated_signals))
    results = {}

    # 1. Dynamic Time Warping — temporal similarity
    dtw_distances = []
    for i in range(n):
        real_s = real_signals[i][:, 0].astype(np.float64)
        gen_s = generated_signals[i][:, 0].astype(np.float64)
        dist = dtw_distance(real_s, gen_s)
        dtw_distances.append(dist)
    
    results['Mean DTW Distance'] = np.mean(dtw_distances)
    results['Std DTW Distance'] = np.std(dtw_distances)

    # 2. Mean Absolute Error
    mae = np.mean(np.abs(real_signals[:n, :, 0] - generated_signals[:n, :, 0]))
    results['MAE (signal)'] = mae

    # 3. Signal Variance
    real_var = np.var(real_signals[:n, :, 0])
    gen_var = np.var(generated_signals[:n, :, 0])
    results['Real Variance'] = real_var
    results['Generated Variance'] = gen_var
    results['Variance Ratio'] = gen_var / (real_var + 1e-10)

    # 4. KL Divergence (histogram-based)
    real_flat = real_signals[:n, :, 0].flatten()
    gen_flat = generated_signals[:n, :, 0].flatten()
    real_hist, bins = np.histogram(real_flat, bins=50, density=True)
    gen_hist, _ = np.histogram(gen_flat, bins=bins, density=True)
    real_hist = real_hist + 1e-10
    gen_hist = gen_hist + 1e-10
    results['KL Divergence'] = entropy(real_hist, gen_hist)

    return results


def compute_counterfactual_metrics(original_signal, counterfactuals):
    """
    Compute DTW distances for counterfactual scenarios.
    
    Args:
        original_signal: Original signal (1D array)
        counterfactuals: Dictionary of counterfactual signals
        
    Returns:
        Dictionary of DTW distances
    """
    metrics = {}
    orig_sig = original_signal.astype(np.float64)
    
    for name, func_output in counterfactuals.items():
        d = dtw_distance(orig_sig, func_output.astype(np.float64))
        metrics[name] = d
    
    return metrics


def print_metrics(metrics, title="Evaluation Metrics"):
    """Print formatted metrics"""
    print('\n' + '='*50)
    print(f'📊 {title}')
    print('='*50)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f'  {k:<30}: {v:.6f}')
        else:
            print(f'  {k:<30}: {v}')
