"""
V2 Paper-style Loss Curves.
"""
import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 12, 'font.family': 'serif', 'axes.linewidth': 1.3,
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'figure.dpi': 150, 'legend.framealpha': 0.95,
})

OUTPUT_DIR = 'draw_fig/paper_figures_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

METHODS = {
    'Baseline':    {'file': 'A0.log', 'color': '#000000', 'ls': '-',  'mk': 'o', 'lw': 2.5},
    'Static-8b':   {'file': 'A1.log', 'color': '#1565C0', 'ls': '--', 'mk': 's', 'lw': 2.0},
    'Static-4b':   {'file': 'A2.log', 'color': '#78909C', 'ls': ':',  'mk': 'D', 'lw': 2.0},
    'GADBA':       {'file': 'A3.log', 'color': '#2E7D32', 'ls': '-.', 'mk': '^', 'lw': 2.0},
    'VAFA':        {'file': 'A4.log', 'color': '#E65100', 'ls': '--', 'mk': 'v', 'lw': 1.8},
    'AQC':         {'file': 'A5.log', 'color': '#6A1B9A', 'ls': ':',  'mk': 'P', 'lw': 1.8},
    'GADBA+VAFA':  {'file': 'A6.log', 'color': '#00838F', 'ls': '-.', 'mk': 'X', 'lw': 1.8},
    'FedQAT-V2':   {'file': 'A7.log', 'color': '#C62828', 'ls': '-',  'mk': '*', 'lw': 2.8},
}


def parse_loss(path):
    if not os.path.exists(path): return None
    with open(path) as f: content = f.read()
    m = re.findall(r"'loss': ([0-9.]+)", content)
    return [float(x) for x in m] if m else None


def smooth(data, w=0.5):
    s = [data[0]]
    for v in data[1:]: s.append(s[-1]*w + v*(1-w))
    return s


def plot_main():
    """Main loss curves - all 8 methods."""
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for name, cfg in METHODS.items():
        log_path = f"output/v2_ablation/logs/{cfg['file']}"
        losses = parse_loss(log_path)
        if not losses: continue
        rounds = list(range(1, len(losses)+1))
        # Light raw data
        ax.plot(rounds, losses, color=cfg['color'], alpha=0.06, linewidth=0.4)
        # Bold smoothed curve
        s = smooth(losses, 0.5)
        ax.plot(rounds, s, color=cfg['color'], ls=cfg['ls'], lw=cfg['lw'],
                label=name, marker=cfg['mk'], markevery=max(1,len(rounds)//15),
                markersize=5, markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xlabel('Training Step', fontsize=14)
    ax.set_ylabel('Training Loss', fontsize=14)
    ax.set_title('FedQAT-Math V2: Ablation Study', fontsize=15, fontweight='bold', pad=12)
    ax.legend(fontsize=9, loc='upper right', ncol=2, columnspacing=1.5)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_loss_curves.{fmt}', dpi=200, bbox_inches='tight')
    print("Saved: v2_loss_curves.png/pdf")
    plt.close()


def plot_focused():
    """Focused view: only QAT methods (A0, A2, A3, A7)."""
    focused = {
        'Baseline (FP32)':    METHODS['Baseline'],
        'Static 4-bit':       METHODS['Static-4b'],
        'GADBA':              METHODS['GADBA'],
        'FedQAT-V2 (Ours)':   METHODS['FedQAT-V2'],
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, cfg in focused.items():
        log_path = f"output/v2_ablation/logs/{cfg['file']}"
        losses = parse_loss(log_path)
        if not losses: continue
        rounds = list(range(1, len(losses)+1))
        ax.plot(rounds, losses, color=cfg['color'], alpha=0.06, linewidth=0.4)
        s = smooth(losses, 0.5)
        lw = cfg['lw'] + 0.3 if 'Ours' in name else cfg['lw']
        ax.plot(rounds, s, color=cfg['color'], ls=cfg['ls'], lw=lw,
                label=name, marker=cfg['mk'], markevery=max(1,len(rounds)//12),
                markersize=6, markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xlabel('Training Step', fontsize=13)
    ax.set_ylabel('Training Loss', fontsize=13)
    ax.set_title('Key Methods Comparison', fontsize=14, fontweight='bold', pad=10)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_loss_focused.{fmt}', dpi=200, bbox_inches='tight')
    print("Saved: v2_loss_focused.png/pdf")
    plt.close()


def plot_final_bar():
    """Final loss bar chart."""
    names, losses, colors = [], [], []
    for name, cfg in METHODS.items():
        log_path = f"output/v2_ablation/logs/{cfg['file']}"
        losses_data = parse_loss(log_path)
        if losses_data:
            names.append(name)
            losses.append(losses_data[-1])
            colors.append(cfg['color'])

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(names)), losses, color=colors, edgecolor='white',
                  linewidth=1.5, width=0.55)
    for bar, val in zip(bars, losses):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9, rotation=25, ha='right')
    ax.set_ylabel('Final Training Loss', fontsize=13)
    ax.set_title('Final Loss after 100 FL Rounds (r=32)', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.2)
    ax.set_axisbelow(True)

    plt.tight_layout()
    for fmt in ['png', 'pdf']:
        plt.savefig(f'{OUTPUT_DIR}/v2_final_loss_bar.{fmt}', dpi=200, bbox_inches='tight')
    print("Saved: v2_final_loss_bar.png/pdf")
    plt.close()


if __name__ == '__main__':
    print("Generating V2 paper figures ...")
    plot_main()
    plot_focused()
    plot_final_bar()
    print(f"All saved to {OUTPUT_DIR}/")
