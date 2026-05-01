"""
Visualization utilities for AutoCausal-CAN
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from config import OUTPUT_DIR


def create_output_dir():
    """Create output directory if it doesn't exist"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_sample_signal(data, title="Sample CAN Signal", filename="sample_signal.png"):
    """Plot a sample signal"""
    create_output_dir()
    plt.figure(figsize=(12, 4))
    plt.plot(data.iloc[:, 0] if hasattr(data, 'iloc') else data[:, 0], alpha=0.8)
    plt.title(title)
    plt.xlabel('Timestep')
    plt.ylabel('Signal Value')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_fault_timeline(fault_status, filename="fault_timeline.png"):
    """Plot fault status timeline"""
    create_output_dir()
    plt.figure(figsize=(12, 3))
    plt.fill_between(range(len(fault_status)), fault_status, alpha=0.6, color='red')
    plt.title('Fault Status Timeline (1 = Fault, 0 = Normal)')
    plt.xlabel('Timestep')
    plt.ylabel('Fault Status')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_training_history(history, metric='accuracy', filename=None):
    """Plot training history"""
    create_output_dir()
    plt.figure(figsize=(7, 4))
    if 'train' in history and 'val' in history:
        plt.plot(history['train'], label='Train')
        plt.plot(history['val'], label='Validation')
    else:
        for key, values in history.items():
            plt.plot(values, label=key.capitalize())
    
    plt.title(f'Training {metric.capitalize()}')
    plt.xlabel('Epoch')
    plt.ylabel(metric.capitalize() if metric != 'loss' else 'Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_reconstruction(original, reconstructed, title="Reconstruction", 
                       label_type="Normal", filename=None):
    """Plot original vs reconstructed signal"""
    create_output_dir()
    plt.figure(figsize=(8, 4))
    plt.plot(original, label='Original', color='blue', linewidth=2)
    plt.plot(reconstructed, label='Reconstructed', color='orange', linewidth=2, linestyle='--')
    plt.title(f'{title} — {label_type} Signal')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_reconstruction_error(original, reconstructed, label_type="Normal", filename=None):
    """Plot reconstruction error"""
    create_output_dir()
    plt.figure(figsize=(8, 3))
    plt.plot(np.abs(original - reconstructed), color='red', linewidth=1.5)
    plt.title(f'Reconstruction Error — {label_type}')
    plt.ylabel('|Error|')
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_generated_signals(signals, title="Generated Signals", color='blue', filename=None):
    """Plot multiple generated signals"""
    create_output_dir()
    plt.figure(figsize=(8, 5))
    for i in range(len(signals)):
        plt.plot(signals[i][:, 0], alpha=0.7, label=f'Sample {i+1}' if i == 0 else '')
    
    plt.title(title, fontsize=13)
    plt.xlabel('Timestep')
    plt.ylabel('Normalized Value')
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_counterfactual(base_signal, counterfactual_signal, name="Counterfactual",
                       color='green', filename=None):
    """Plot counterfactual scenario"""
    create_output_dir()
    plt.figure(figsize=(10, 6))
    plt.plot(base_signal, color='gray', linewidth=1, linestyle='--', alpha=0.5, label='Baseline')
    plt.plot(counterfactual_signal, color=color, linewidth=2, label=name)
    plt.title(f'🔀 Counterfactual Scenario: {name}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Timestep')
    plt.ylabel('Value')
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_latent_space(z_2d, labels, title="Latent Space", filename=None):
    """Plot latent space visualization"""
    create_output_dir()
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], c=labels, cmap='RdYlGn_r',
                         alpha=0.7, s=25, edgecolors='none')
    plt.colorbar(scatter, label='0=Normal  1=Fault')
    plt.title(title, fontsize=13)
    plt.xlabel('t-SNE Dim 1')
    plt.ylabel('t-SNE Dim 2')
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_signal_distribution(real_signals, generated_signals, filename=None):
    """Plot signal value distribution comparison"""
    create_output_dir()
    plt.figure(figsize=(8, 5))
    plt.hist(real_signals[:, :, 0].flatten(), bins=40, alpha=0.6, 
            label='Real', color='blue', density=True)
    plt.hist(generated_signals[:, :, 0].flatten(), bins=40, alpha=0.6, 
            label='Generated', color='red', density=True)
    plt.title('Signal Value Distribution: Real vs Generated')
    plt.legend()
    plt.xlabel('Normalized Value')
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_dtw_per_sample(dtw_distances, filename=None):
    """Plot DTW distance per sample"""
    create_output_dir()
    plt.figure(figsize=(8, 5))
    plt.plot(dtw_distances, marker='o', markersize=4, linewidth=1.5, color='purple')
    plt.axhline(np.mean(dtw_distances), color='red', linestyle='--', 
               label=f'Mean={np.mean(dtw_distances):.3f}')
    plt.title('DTW Distance per Sample (Real vs Reconstructed)')
    plt.xlabel('Sample Index')
    plt.ylabel('DTW Distance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()


def plot_variance_comparison(real_var, gen_var, filename=None):
    """Plot variance comparison"""
    create_output_dir()
    plt.figure(figsize=(8, 5))
    plt.bar(['Real', 'Generated'], [real_var, gen_var], 
           color=['blue', 'red'], alpha=0.7, edgecolor='black')
    plt.title('Signal Variance: Real vs Generated')
    plt.ylabel('Variance')
    plt.grid(True, alpha=0.3, axis='y')
    
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.show()
