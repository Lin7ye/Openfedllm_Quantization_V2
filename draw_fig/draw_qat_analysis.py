"""
QAT (Quantization-Aware Training) Visualization Tools.

Generates analysis plots for QAT experiments:
1. Bit allocation heatmap over FL rounds
2. Quantization noise trajectory
3. Communication savings over rounds
4. Sensitivity profile (which layers get which precision)
5. Loss comparison: QAT vs non-QAT baseline
6. Phase transition visualization

Usage:
    conda activate openfedllm
    python draw_fig/draw_qat_analysis.py --qat_dir output/qat_sft/... --baseline_dir output/sft/...
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from pathlib import Path


def load_qat_sensitivity(qat_dir):
    """Load QAT sensitivity analysis from JSON file."""
    path = os.path.join(qat_dir, "qat_sensitivity.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_allocation_history(qat_dir):
    """Load bit allocation history from JSON file."""
    path = os.path.join(qat_dir, "qat_allocation_history.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_eval_loss(path):
    """Load evaluation loss from .npy file."""
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)


def plot_bit_allocation_heatmap(allocations, save_path=None):
    """
    Plot bit allocation as a heatmap over FL rounds.

    X-axis: FL round
    Y-axis: Layer name
    Color: bit width (4=blue, 8=orange)
    """
    if not allocations:
        print("[SKIP] No allocation data for heatmap")
        return

    # Collect all unique layer names
    all_layers = []
    for alloc in allocations:
        for name in alloc:
            if name not in all_layers:
                all_layers.append(name)

    # Build matrix: rounds x layers
    n_rounds = len(allocations)
    n_layers = len(all_layers)
    bit_matrix = np.zeros((n_layers, n_rounds))

    for r, alloc in enumerate(allocations):
        for l, layer in enumerate(all_layers):
            bit_matrix[l, r] = alloc.get(layer, 0)

    # Shorten layer names for display
    short_names = [name.split('.')[-1] if '.' in name else name for name in all_layers]
    # Further shorten by removing duplicate prefixes
    if len(short_names) > 0 and len(short_names[0]) > 15:
        short_names = [name[:15] for name in short_names]

    fig, ax = plt.subplots(figsize=(max(12, n_rounds * 0.1), max(4, n_layers * 0.4)))

    # Custom colormap: 4-bit=blue, 8-bit=orange
    cmap = mcolors.ListedColormap(['#2196F3', '#FF9800'])
    bounds = [0, 6, 9]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    im = ax.imshow(bit_matrix, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')

    ax.set_xlabel('FL Round', fontsize=12)
    ax.set_ylabel('Layer', fontsize=12)
    ax.set_title('QAT Bit Allocation Heatmap Over Training Rounds', fontsize=14)

    ax.set_yticks(range(n_layers))
    ax.set_yticklabels(short_names, fontsize=8)

    # Show round numbers every 10%
    step = max(1, n_rounds // 10)
    ax.set_xticks(range(0, n_rounds, step))
    ax.set_xticklabels(range(0, n_rounds, step), fontsize=8)

    # Legend
    legend_elements = [
        Patch(facecolor='#2196F3', label='4-bit (Low/Mid)'),
        Patch(facecolor='#FF9800', label='8-bit (High)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved bit allocation heatmap to {save_path}")
    plt.close()


def plot_noise_trajectory(noise_history, save_path=None):
    """
    Plot quantization noise over FL rounds.

    Shows how quantization noise evolves as the model learns.
    """
    if not noise_history:
        print("[SKIP] No noise data for trajectory")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    rounds = range(len(noise_history))
    ax.plot(rounds, noise_history, 'b-', linewidth=1.5, alpha=0.8, label='Avg Quantization Noise')
    ax.fill_between(rounds, noise_history, alpha=0.2, color='blue')

    ax.set_xlabel('FL Round', fontsize=12)
    ax.set_ylabel('Average Quantization Noise', fontsize=12)
    ax.set_title('Quantization Noise Trajectory During Training', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved noise trajectory to {save_path}")
    plt.close()


def plot_communication_savings(allocations, save_path=None):
    """
    Plot communication savings ratio over FL rounds.

    Shows how much bandwidth is saved compared to FP32.
    """
    if not allocations:
        print("[SKIP] No allocation data for savings plot")
        return

    savings = []
    for alloc in allocations:
        if alloc:
            avg_bits = sum(alloc.values()) / len(alloc)
            savings.append(avg_bits / 32.0)
        else:
            savings.append(1.0)

    fig, ax = plt.subplots(figsize=(10, 5))

    rounds = range(len(savings))
    ax.plot(rounds, savings, 'g-', linewidth=2, label='Bits/FP32 Ratio')
    ax.axhline(y=0.25, color='r', linestyle='--', alpha=0.5, label='25% (4-bit target)')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='50% (8-bit target)')
    ax.fill_between(rounds, savings, alpha=0.15, color='green')

    ax.set_xlabel('FL Round', fontsize=12)
    ax.set_ylabel('Communication Ratio (bits/32)', fontsize=12)
    ax.set_title('Communication Savings Over Training Rounds', fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved communication savings to {save_path}")
    plt.close()


def plot_sensitivity_profile(sensitivity_history, save_path=None):
    """
    Plot the sensitivity profile of layers (latest snapshot).

    Shows which layers are most sensitive to quantization.
    """
    if not sensitivity_history:
        print("[SKIP] No sensitivity data for profile")
        return

    # Use the latest sensitivity snapshot
    latest = sensitivity_history[-1] if sensitivity_history else {}
    if not latest:
        print("[SKIP] Empty sensitivity data")
        return

    # Sort by sensitivity
    sorted_items = sorted(latest.items(), key=lambda x: x[1], reverse=True)
    names = [item[0].split('.')[-1] if '.' in item[0] else item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.35)))

    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(names)))
    bars = ax.barh(range(len(names)), values, color=colors, edgecolor='gray', linewidth=0.5)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Normalized Sensitivity Score', fontsize=12)
    ax.set_title('Layer Sensitivity to Quantization', fontsize=14)
    ax.invert_yaxis()

    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved sensitivity profile to {save_path}")
    plt.close()


def plot_phase_transitions(num_rounds, phase_ratios, save_path=None):
    """
    Visualize the 3-phase quantization curriculum.
    """
    phase1_end = int(num_rounds * phase_ratios[0])
    phase2_end = int(num_rounds * (phase_ratios[0] + phase_ratios[1]))

    fig, ax = plt.subplots(figsize=(12, 3))

    # Phase backgrounds
    ax.axvspan(0, phase1_end, alpha=0.2, color='green', label='Phase 1: Concept Acquisition')
    ax.axvspan(phase1_end, phase2_end, alpha=0.2, color='orange', label='Phase 2: Strategy Generalization')
    ax.axvspan(phase2_end, num_rounds, alpha=0.2, color='red', label='Phase 3: Fine-tuning')

    # Phase labels
    ax.text(phase1_end / 2, 0.5, 'Concept\nAcquisition\n(High Precision)',
            ha='center', va='center', fontsize=10, fontweight='bold', color='green')
    ax.text((phase1_end + phase2_end) / 2, 0.5, 'Strategy\nGeneralization\n(Mixed Precision)',
            ha='center', va='center', fontsize=10, fontweight='bold', color='orange')
    ax.text((phase2_end + num_rounds) / 2, 0.5, 'Fine-tuning\n(Loss-Adaptive)',
            ha='center', va='center', fontsize=10, fontweight='bold', color='red')

    ax.set_xlim(0, num_rounds)
    ax.set_ylim(0, 1)
    ax.set_xlabel('FL Round', fontsize=12)
    ax.set_title('Quantization Curriculum: Three-Phase Training', fontsize=14)
    ax.set_yticks([])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved phase transitions to {save_path}")
    plt.close()


def plot_loss_comparison(qat_dir, baseline_dir=None, save_path=None):
    """
    Plot QAT loss curve, optionally comparing with baseline.
    """
    qat_loss_path = os.path.join(qat_dir, "eval_loss_list.npy")
    qat_loss = load_eval_loss(qat_loss_path)

    if qat_loss is None:
        print("[SKIP] No QAT loss data")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(range(len(qat_loss)), qat_loss, 'b-', linewidth=2, label='QAT Training')

    if baseline_dir:
        baseline_loss_path = os.path.join(baseline_dir, "eval_loss_list.npy")
        baseline_loss = load_eval_loss(baseline_loss_path)
        if baseline_loss is not None:
            ax.plot(range(len(baseline_loss)), baseline_loss, 'r--', linewidth=2, label='Baseline (No QAT)')

    ax.set_xlabel('Evaluation Point', fontsize=12)
    ax.set_ylabel('Test Loss', fontsize=12)
    ax.set_title('Training Loss: QAT vs Baseline', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[QAT-Viz] Saved loss comparison to {save_path}")
    plt.close()


def generate_all_plots(qat_dir, baseline_dir=None, output_dir=None):
    """Generate all QAT analysis plots."""
    if output_dir is None:
        output_dir = os.path.join(qat_dir, "qat_plots")
    os.makedirs(output_dir, exist_ok=True)

    print(f"[QAT-Viz] Generating plots in {output_dir}")

    # Load data
    sensitivity_data = load_qat_sensitivity(qat_dir)
    allocations = load_allocation_history(qat_dir)

    # 1. Bit allocation heatmap
    plot_bit_allocation_heatmap(
        allocations,
        save_path=os.path.join(output_dir, "bit_allocation_heatmap.png")
    )

    # 2. Noise trajectory
    noise_history = sensitivity_data.get('noise_history', []) if sensitivity_data else []
    plot_noise_trajectory(
        noise_history,
        save_path=os.path.join(output_dir, "noise_trajectory.png")
    )

    # 3. Communication savings
    plot_communication_savings(
        allocations,
        save_path=os.path.join(output_dir, "communication_savings.png")
    )

    # 4. Sensitivity profile
    sensitivity_history = sensitivity_data.get('sensitivity_history', []) if sensitivity_data else []
    plot_sensitivity_profile(
        sensitivity_history,
        save_path=os.path.join(output_dir, "sensitivity_profile.png")
    )

    # 5. Phase transitions
    if sensitivity_data and allocations:
        # Infer phase ratios from allocation pattern
        plot_phase_transitions(
            num_rounds=len(allocations),
            phase_ratios=(0.3, 0.4, 0.3),  # default
            save_path=os.path.join(output_dir, "phase_transitions.png")
        )

    # 6. Loss comparison
    plot_loss_comparison(
        qat_dir,
        baseline_dir=baseline_dir,
        save_path=os.path.join(output_dir, "loss_comparison.png")
    )

    print(f"[QAT-Viz] All plots generated in {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='QAT Analysis Visualization')
    parser.add_argument('--qat_dir', type=str, required=True,
                        help='Path to QAT experiment output directory')
    parser.add_argument('--baseline_dir', type=str, default=None,
                        help='Path to baseline (non-QAT) experiment output directory')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for plots (default: qat_dir/qat_plots)')
    args = parser.parse_args()

    generate_all_plots(
        qat_dir=args.qat_dir,
        baseline_dir=args.baseline_dir,
        output_dir=args.output_dir,
    )
