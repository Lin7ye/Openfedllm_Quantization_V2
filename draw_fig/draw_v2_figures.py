"""
FedQAT-Math V2: Paper Figures.
Generates publication-quality plots for V2 ablation study.
"""
import re, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

plt.rcParams.update({
    'font.size': 12, 'font.family': 'serif', 'axes.linewidth': 1.3,
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'figure.dpi': 150, 'legend.framealpha': 0.95,
})

OUTPUT_DIR = 'draw_fig/paper_figures_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

V2_DIR = 'output/v2_ablation'
EXPERIMENTS = {
    'Baseline':   {'log': f'{V2_DIR}/logs/A0.log', 'color': '#000000', 'ls': '-',  'mk': 'o', 'lw': 2.5},
    'Static-8b':  {'log': f'{V2_DIR}/logs/A1.log', 'color': '#78909C', 'ls': '--', 'mk': 's', 'lw': 1.8},
    'Static-4b':  {'log': f'{V2_DIR}/logs/A2.log', 'color': '#B0BEC5', 'ls': ':',  'mk': 'D', 'lw': 1.8},
    'GADBA':      {'log': f'{V2_DIR}/logs/A3.log', 'color': '#1976D2', 'ls': '--', 'mk': '^', 'lw': 2.0},
    'VAFA':       {'log': f'{V2_DIR}/logs/A4.log', 'color': '#F57C00', 'ls': '-.', 'mk': 'v', 'lw': 2.0},
    'AQC':        {'log': f'{V2_DIR}/logs/A5.log', 'color': '#388E3C', 'ls': ':',  'mk': 'D', 'lw': 2.0},
    'GADBA+VAFA': {'log': f'{V2_DIR}/logs/A6.log', 'color': '#7B1FA2', 'ls': '--', 'mk': 'P', 'lw': 2.0},
    'FedQAT-V2':  {'log': f'{V2_DIR}/logs/A7.log', 'color': '#D32F2F', 'ls': '-',  'mk': 'P', 'lw': 2.8},
}


def parse_train_loss(log_path):
    if not os.path.exists(log_path): return None
    with open(log_path) as f: content = f.read()
    m = re.findall(r"'train_loss': ([0-9.]+)", content)
    return [float(x) for x in m] if m else None


def parse_v2_metrics(exp_dir):
    """Load v2_metrics.json for communication/bitwidth tracking."""
    pattern = f'{exp_dir}/**/v2_metrics.json'
    import glob
    files = glob.glob(pattern, recursive=True)
    if not files: return None
    with open(files[0]) as f: return json.load(f)


def smooth(data, w=0.5):
    s = [data[0]]
    for v in data[1:]: s.append(s[-1]*w + v*(1-w))
    return s


def fig1_convergence():
    """All 8 methods loss curves."""
    fig, ax = plt.subplots(figsize=(12, 7))
    for name, cfg in EXPERIMENTS.items():
        losses = parse_train_loss(cfg['log'])
        if not losses: continue
        rounds = list(range(1, len(losses)+1))
        ax.plot(rounds, losses, color=cfg['color'], alpha=0.08, linewidth=0.5)
        s = smooth(losses)
        ax.plot(rounds, s, color=cfg['color'], ls=cfg['ls'], lw=cfg['lw'],
                label=name, marker=cfg['mk'], markevery=max(1,len(rounds)//12),
                markersize=5, markeredgecolor='white', markeredgewidth=0.5)
    ax.set_xlabel('Communication Round', fontsize=14)
    ax.set_ylabel('Training Loss', fontsize=14)
    ax.set_title('FedQAT-Math V2: Training Convergence', fontsize=15, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='upper right', ncol=3)
    ax.grid(True, alpha=0.25); ax.set_xlim(left=0)
    plt.tight_layout()
    for fmt in ['png','pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_convergence.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: v2_convergence.png/pdf")
    plt.close()


def fig2_final_loss_bar():
    """Final loss comparison bar chart."""
    names, losses, colors = [], [], []
    for name, cfg in EXPERIMENTS.items():
        l = parse_train_loss(cfg['log'])
        if l: names.append(name); losses.append(l[-1]); colors.append(cfg['color'])

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(names)), losses, color=colors, edgecolor='white', linewidth=1.5, width=0.55)
    for bar, val in zip(bars, losses):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, rotation=25, ha='right')
    ax.set_ylabel('Final Training Loss', fontsize=13)
    ax.set_title('Final Loss after 100 FL Rounds', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.25)
    plt.tight_layout()
    for fmt in ['png','pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_final_loss.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: v2_final_loss.png/pdf")
    plt.close()


def fig3_comm_efficiency():
    """Communication efficiency: loss vs bitwidth scatter + convergence speed."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Panel (a): Convergence speed
    target = 2.0
    for name, cfg in EXPERIMENTS.items():
        losses = parse_train_loss(cfg['log'])
        if not losses: continue
        hit = next((i+1 for i,l in enumerate(losses) if l <= target), len(losses))
        ax1.barh(name, hit, color=cfg['color'], edgecolor='white', height=0.5)
        ax1.text(hit+1, name, f'{hit}', va='center', fontsize=9, fontweight='bold')
    ax1.set_xlabel(f'Rounds to loss ≤ {target}', fontsize=12)
    ax1.set_title('(a) Convergence Speed', fontsize=13, fontweight='bold')
    ax1.grid(True, axis='x', alpha=0.25); ax1.invert_yaxis()

    # Panel (b): Bitwidth vs Loss
    for name, cfg in EXPERIMENTS.items():
        losses = parse_train_loss(cfg['log'])
        metrics = parse_v2_metrics(cfg['log'].replace('/logs/','/'))
        if not losses or not metrics: continue
        # Compute average bitwidth from metrics
        avg_bits = np.mean([m.get('avg_bitwidth', 32) for m in metrics])
        ax2.scatter(avg_bits, losses[-1], color=cfg['color'], s=150, zorder=5,
                   edgecolors='white', linewidths=1.5)
        ax2.annotate(name, (avg_bits, losses[-1]),
                    textcoords="offset points", xytext=(8,5), fontsize=9)
    ax2.set_xlabel('Average Bit-width', fontsize=12)
    ax2.set_ylabel('Final Loss', fontsize=12)
    ax2.set_title('(b) Communication Efficiency', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.25)
    ax2.axvline(x=32, color='gray', ls=':', alpha=0.4)

    plt.tight_layout(w_pad=3)
    for fmt in ['png','pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_efficiency.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: v2_efficiency.png/pdf")
    plt.close()


def fig4_bitwidth_trajectory():
    """Average bitwidth over rounds from v2_metrics.json."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, cfg in EXPERIMENTS.items():
        metrics = parse_v2_metrics(cfg['log'].replace('/logs/','/'))
        if not metrics: continue
        rounds = [m['round'] for m in metrics]
        bits = [m.get('avg_bitwidth', 32) for m in metrics]
        ax.plot(rounds, bits, color=cfg['color'], ls=cfg['ls'], lw=cfg['lw'],
                label=name, marker=cfg['mk'], markevery=max(1,len(rounds)//10),
                markersize=4, markeredgecolor='white')
    ax.set_xlabel('Communication Round', fontsize=13)
    ax.set_ylabel('Average Bit-width', fontsize=13)
    ax.set_title('Dynamic Bit-width Allocation Over Training', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, ncol=3)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    for fmt in ['png','pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_bitwidth_trajectory.{fmt}', dpi=200, bbox_inches='tight')
    print("  Saved: v2_bitwidth_trajectory.png/pdf")
    plt.close()


if __name__ == '__main__':
    print("=" * 50)
    print("FedQAT-Math V2: Paper Figures")
    print("=" * 50)
    fig1_convergence()
    fig2_final_loss_bar()
    fig3_comm_efficiency()
    fig4_bitwidth_trajectory()
    print(f"\nSaved to: {OUTPUT_DIR}/")
