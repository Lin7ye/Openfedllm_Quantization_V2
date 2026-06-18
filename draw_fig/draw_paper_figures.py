"""
Paper-style Visualizations for FedQAT-Math — Improved version.
"""
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os, json, glob

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'figure.dpi': 150,
    'legend.framealpha': 0.95,
    'legend.edgecolor': '0.8',
})

OUTPUT_DIR = 'draw_fig/paper_figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== Experiment definitions =====
ABLATION = {
      'Baseline':    {'log': 'output/expA_ablation/logs/A0.log', 'color': '#000000', 'ls': '-',  'mk': 'o', 'lw': 2.5},
    'DBA':         {'log': 'output/expA_ablation/logs/A1.log', 'color': '#1976D2', 'ls': '--', 'mk': 's', 'lw': 2.0},
    'MPA':         {'log': 'output/expA_ablation/logs/A2.log', 'color': '#F57C00', 'ls': '-.', 'mk': '^', 'lw': 2.0},
    'QC':          {'log': 'output/expA_ablation/logs/A3.log', 'color': '#388E3C', 'ls': ':',  'mk': 'D', 'lw': 2.0},
    'DBA+MPA':     {'log': 'output/expA_ablation/logs/A4.log', 'color': '#7B1FA2', 'ls': '--', 'mk': 'v', 'lw': 2.0},
    'FedQAT-Math': {'log': 'output/expA_ablation/logs/A5.log', 'color': '#D32F2F', 'ls': '-',  'mk': 'P', 'lw': 2.8},
}

GENERALIZATION = {
    'FedQAT (IID)':      {'log': 'output/expB_generalization/logs/B1.log', 'color': '#00897B', 'ls': '-',  'mk': 'o', 'lw': 2.0},
    'FedQAT (FedAdam)':  {'log': 'output/expB_generalization/logs/B2.log', 'color': '#5E35B1', 'ls': '--', 'mk': 's', 'lw': 2.0},
    'FedQAT (20K)':      {'log': 'output/expB_generalization/logs/B3.log', 'color': '#C62828', 'ls': '-',  'mk': '^', 'lw': 2.5},
}


def parse_train_loss(log_path):
    """Extract per-round train_loss."""
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        content = f.read()
    matches = re.findall(r"'train_loss': ([0-9.]+)", content)
    return [float(m) for m in matches] if matches else None


def smooth(data, weight=0.55):
    """EMA smoothing."""
    s = [data[0]]
    for v in data[1:]:
        s.append(s[-1] * weight + v * (1 - weight))
    return s


def smooth_window(data, window=5):
    """Moving average."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid').tolist()


# =====================================================================
# Figure 1: Ablation Loss Curves (改进版)
# =====================================================================
def fig1_ablation_curves():
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for name, cfg in ABLATION.items():
        losses = parse_train_loss(cfg['log'])
        if not losses:
            continue
        rounds = list(range(1, len(losses)+1))

        # 淡色原始数据
        ax.plot(rounds, losses, color=cfg['color'], alpha=0.08, linewidth=0.5)
        # 粗线平滑曲线
        s = smooth(losses, weight=0.5)
        ax.plot(rounds, s, color=cfg['color'], linestyle=cfg['ls'],
                linewidth=cfg['lw'], label=name,
                marker=cfg['mk'], markevery=max(1, len(rounds)//12), markersize=5,
                markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xlabel('Communication Round', fontsize=13)
    ax.set_ylabel('Training Loss', fontsize=13)
    ax.set_title('Ablation Study: Training Convergence', fontsize=14, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_xlim(left=0)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig1_ablation_curves.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig1_ablation_curves.png/pdf")
    plt.close()


# =====================================================================
# Figure 2: Final Loss Bar Chart (改进版)
# =====================================================================
def fig2_loss_bars():
    names, losses, colors = [], [], []
    for name, cfg in ABLATION.items():
        l = parse_train_loss(cfg['log'])
        if l:
            names.append(name)
            losses.append(l[-1])
            colors.append(cfg['color'])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(range(len(names)), losses, color=colors, edgecolor='white',
                  linewidth=1.5, width=0.55, zorder=3)

    for bar, val in zip(bars, losses):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10, rotation=20, ha='right')
    ax.set_ylabel('Final Training Loss', fontsize=12)
    ax.set_title('Final Loss after 100 FL Rounds', fontsize=13, fontweight='bold', pad=10)
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig2_loss_bars.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig2_loss_bars.png/pdf")
    plt.close()


# =====================================================================
# Figure 3: Generalization Loss Curves (B1-B3 + Baseline)
# =====================================================================
def fig3_generalization():
    fig, ax = plt.subplots(figsize=(11, 6.5))

    # 画 Baseline 作为参考
    bl = parse_train_loss(ABLATION['Baseline']['log'])
    if bl:
        ax.plot(range(1, len(bl)+1), smooth(bl), color='#000000', ls='--',
                lw=1.8, alpha=0.5, label='Baseline (10K)')

    # 画 Ours (A5) 作为参考
    ours_10k = parse_train_loss(ABLATION['FedQAT-Math']['log'])
    if ours_10k:
        ax.plot(range(1, len(ours_10k)+1), smooth(ours_10k), color='#D32F2F', ls='--',
                lw=1.8, alpha=0.5, label='FedQAT-Math (10K)')

    # 画 B1-B3
    for name, cfg in GENERALIZATION.items():
        losses = parse_train_loss(cfg['log'])
        if not losses:
            continue
        rounds = list(range(1, len(losses)+1))
        ax.plot(rounds, losses, color=cfg['color'], alpha=0.08, linewidth=0.5)
        s = smooth(losses, weight=0.5)
        ax.plot(rounds, s, color=cfg['color'], linestyle=cfg['ls'],
                linewidth=cfg['lw'], label=name,
                marker=cfg['mk'], markevery=max(1, len(rounds)//10), markersize=5,
                markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xlabel('Communication Round', fontsize=13)
    ax.set_ylabel('Training Loss', fontsize=13)
    ax.set_title('Generalization: Different Settings (20K samples)', fontsize=14, fontweight='bold', pad=12)
    ax.legend(fontsize=9, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_xlim(left=0)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig3_generalization.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig3_generalization.png/pdf")
    plt.close()


# =====================================================================
# Figure 4: Convergence Speed Comparison (a) + Communication Efficiency (b)
# =====================================================================
def fig4_two_panel():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Panel (a): 收敛速度对比 ---
    target_loss = 2.0
    for name, cfg in ABLATION.items():
        losses = parse_train_loss(cfg['log'])
        if not losses:
            continue
        # 找到首次达到 target_loss 的轮次
        hit = None
        for i, l in enumerate(losses):
            if l <= target_loss:
                hit = i + 1
                break
        if hit:
            ax1.barh(name, hit, color=cfg['color'], edgecolor='white', linewidth=1, height=0.5)
            ax1.text(hit + 2, name, f'{hit} rounds', va='center', fontsize=9, fontweight='bold')
        else:
            ax1.barh(name, len(losses), color=cfg['color'], edgecolor='white', linewidth=1, height=0.5, alpha=0.4)
            ax1.text(len(losses) + 2, name, f'>{len(losses)}', va='center', fontsize=9, color='gray')

    ax1.set_xlabel(f'Rounds to reach loss ≤ {target_loss}', fontsize=11)
    ax1.set_title('(a) Convergence Speed', fontsize=13, fontweight='bold')
    ax1.grid(True, axis='x', alpha=0.25)
    ax1.invert_yaxis()

    # --- Panel (b): 通信效率 (loss vs 位宽) ---
    bit_configs = {
        'Baseline': 32.0,
        'DBA': 5.36,
        'MPA': 4.00,
        'QC': 4.00,
        'DBA+MPA': 5.36,
        'FedQAT-Math': 5.2,  # estimated, A5 still training
    }
    for name, cfg in ABLATION.items():
        losses = parse_train_loss(cfg['log'])
        if not losses or name not in bit_configs:
            continue
        ax2.scatter(bit_configs[name], losses[-1], color=cfg['color'], s=120, zorder=5,
                    edgecolors='white', linewidths=1.5)
        ax2.annotate(name, (bit_configs[name], losses[-1]),
                     textcoords="offset points", xytext=(8, 5), fontsize=9)

    ax2.set_xlabel('Average Bit-width', fontsize=11)
    ax2.set_ylabel('Final Training Loss', fontsize=11)
    ax2.set_title('(b) Communication Efficiency', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.25)
    ax2.axvline(x=32, color='gray', ls=':', alpha=0.5, label='FP32')

    plt.tight_layout(w_pad=3)
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig4_efficiency.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig4_efficiency.png/pdf")
    plt.close()


# =====================================================================
# Figure 5: Bit Allocation Heatmap
# =====================================================================
def fig5_heatmap():
    sens_path = None
    for root, _, files in os.walk('output/expA_ablation/A5_full'):
        for f in files:
            if f == 'qat_sensitivity.json':
                sens_path = os.path.join(root, f)
                break

    if not sens_path:
        print("  [SKIP] No sensitivity data")
        return

    with open(sens_path) as fp:
        data = json.load(fp)
    alloc = data.get('allocation_history', [])
    if not alloc:
        print("  [SKIP] No allocation history")
        return

    all_layers = []
    for a in alloc:
        for k in a:
            if k not in all_layers:
                all_layers.append(k)

    matrix = np.zeros((len(all_layers), len(alloc)))
    for r, a in enumerate(alloc):
        for l, name in enumerate(all_layers):
            matrix[l, r] = a.get(name, 0)

    short = [n.split('.')[-1] if '.' in n else n for n in all_layers]

    fig, ax = plt.subplots(figsize=(12, max(4, len(all_layers)*0.22)))
    cmap = matplotlib.colors.ListedColormap(['#1565C0', '#EF6C00'])
    norm = matplotlib.colors.BoundaryNorm([0, 6, 9], cmap.N)
    ax.imshow(matrix, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_xlabel('FL Round', fontsize=12)
    ax.set_ylabel('Layer', fontsize=12)
    ax.set_title('Dynamic Bit Allocation Across Training', fontsize=13, fontweight='bold')
    ax.set_yticks(range(len(all_layers)))
    ax.set_yticklabels(short, fontsize=6)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#1565C0', label='4-bit'), Patch(facecolor='#EF6C00', label='8-bit')],
              loc='upper right', fontsize=10)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig5_heatmap.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig5_heatmap.png/pdf")
    plt.close()


# =====================================================================
# Figure 6: Phase Transition
# =====================================================================
def fig6_phases():
    num_rounds = 100
    ratios = (0.3, 0.4, 0.3)
    p1, p2 = int(num_rounds*ratios[0]), int(num_rounds*(ratios[0]+ratios[1]))

    fig, ax = plt.subplots(figsize=(12, 2.5))
    ax.axvspan(0, p1, alpha=0.15, color='#43A047')
    ax.axvspan(p1, p2, alpha=0.15, color='#FB8C00')
    ax.axvspan(p2, num_rounds, alpha=0.15, color='#E53935')

    ax.text(p1/2, 0.5, 'Phase 1\nConcept Acquisition\n(High Precision)', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#2E7D32')
    ax.text((p1+p2)/2, 0.5, 'Phase 2\nStrategy Generalization\n(Mixed Precision)', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#E65100')
    ax.text((p2+num_rounds)/2, 0.5, 'Phase 3\nFine-tuning\n(Loss-Adaptive)', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#C62828')

    ax.set_xlim(0, num_rounds)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_yticks([])
    ax.set_title('Quantization Curriculum: Three-Phase Training Schedule', fontsize=13, fontweight='bold', pad=8)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/fig6_phases.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: fig6_phases.png/pdf")
    plt.close()


# =====================================================================
if __name__ == '__main__':
    print("=" * 50)
    print("Generating Paper Figures (v2)")
    print("=" * 50)
    fig1_ablation_curves()
    fig2_loss_bars()
    fig3_generalization()
    fig4_two_panel()
    fig5_heatmap()
    fig6_phases()
    print(f"\nAll saved to: {OUTPUT_DIR}/")
