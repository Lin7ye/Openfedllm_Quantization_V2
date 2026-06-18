#!/usr/bin/env python3
"""
FedQAT-Math V3: Figure 5 (Communication Cost) & Figure 6 (Pareto Frontier)

Reads corrected convergence_statistics.csv (communication_cost in bytes)
and v2_metrics.json for V2 experiments.

Usage:
    python draw_fig/draw_v3_comm_figures.py
"""

import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ============================================================
# Config
# ============================================================
OUTPUT_BASE = "/home/lingqing/tan/OpenFedLLM/output/v3_c7"
FIG_DIR = "/home/lingqing/tan/OpenFedLLM/draw_fig/paper_figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

EXPERIMENTS = [
    ("C0", "C0_baseline",    "A0", "No Quant (FP16)",    "v2", "#2ca02c"),
    ("C1", "C1_static8bit",  "A1", "Static 8-bit",       "v2", "#1f77b4"),
    ("C2", "C2_static4bit",  "A2", "Static 4-bit",       "v2", "#ff7f0e"),
    ("C3", "C3_v3_oba",      "B1", "OBA",                "v3", "#d62728"),
    ("C4", "C4_v3_blue",     "B2", "BLUE",               "v3", "#9467bd"),
    ("C5", "C5_v3_lqc",      "B3", "LQC",                "v3", "#8c564b"),
    ("C6", "C6_v3_oba_blue", "B4", "OBA+BLUE",           "v3", "#e377c2"),
    ("C7", "C7_v3_full",     "B5", "OBA+BLUE+LQC (Full)","v3", "#17becf"),
]

LINESTYLES = {
    "C0": "-",  "C1": "-",  "C2": "-",
    "C3": "--", "C4": "--", "C5": "--", "C6": "--", "C7": "-",
}
MARKERS = {
    "C0": "o",  "C1": "s",  "C2": "^",
    "C3": "D",  "C4": "v",  "C5": "P",  "C6": "*",  "C7": "X",
}


def load_data():
    """Load cumulative communication (bytes) and final loss for each experiment."""
    results = {}
    for cid, dirname, ablation, label, ver, color in EXPERIMENTS:
        if ver == "v2":
            path = os.path.join(OUTPUT_BASE, dirname, "v2_metrics.json")
            with open(path) as f:
                data = json.load(f)
            cum_bytes = np.cumsum([r["communication_bytes"] for r in data])
            rounds = np.array([r["round"] for r in data])
        else:
            path = os.path.join(OUTPUT_BASE, dirname, "convergence_statistics.csv")
            with open(path) as f:
                rows = list(csv.DictReader(f))
            cum_bytes = np.cumsum([float(r["communication_cost"]) for r in rows])
            rounds = np.array([int(r["round"]) for r in rows])

        # Get final loss from training log
        log_path = os.path.join(OUTPUT_BASE, "logs", f"{cid}.log")
        final_loss = None
        if os.path.exists(log_path):
            import re
            with open(log_path) as f:
                content = f.read()
            m = re.search(r"'train_loss': ([0-9.]+)", content)
            if m:
                final_loss = float(m.group(1))

        avg_bits = cum_bytes[-1] / (len(rounds) - 1) / (cum_bytes[-1] / cum_bytes[0] * 308e6) if len(rounds) > 1 else 0

        results[cid] = {
            "rounds": rounds,
            "cum_bytes": cum_bytes,
            "total_gb": cum_bytes[-1] / 1024**3,
            "final_loss": final_loss,
            "label": label,
            "color": color,
            "ls": LINESTYLES[cid],
            "marker": MARKERS[cid],
        }
    return results


def fig5_communication_cost(results):
    """Figure 5: Cumulative communication cost over rounds."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for cid, d in results.items():
        ax.plot(
            d["rounds"], d["cum_bytes"] / 1024**3,
            label=f'{d["label"]} ({d["total_gb"]:.1f} GB)',
            color=d["color"], linestyle=d["ls"], marker=d["marker"],
            markevery=20, markersize=5, linewidth=1.5,
        )

    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel("Cumulative Communication (GB)", fontsize=12)
    ax.set_title("Figure 5: Communication Cost Comparison", fontsize=13)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 200)

    for fmt in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"fig5_communication_cost.{fmt}")
        plt.savefig(path, dpi=200, bbox_inches="tight")
    print("  Saved: fig5_communication_cost.png/pdf")
    plt.close()


def fig6_pareto(results):
    """Figure 6: Pareto Frontier — Communication vs Loss."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for cid, d in results.items():
        if d["final_loss"] is None:
            continue
        ax.scatter(
            d["total_gb"], d["final_loss"],
            color=d["color"], marker=d["marker"], s=120,
            edgecolors="black", linewidths=0.5, zorder=5,
        )
        offset = (0.3, 0.05) if cid != "C5" else (0.3, -0.08)
        ax.annotate(
            d["label"], (d["total_gb"], d["final_loss"]),
            textcoords="offset points", xytext=(8, 5),
            fontsize=8.5, color=d["color"],
        )

    # Draw approximate Pareto front
    pareto_pts = []
    for cid, d in results.items():
        if d["final_loss"] is not None:
            pareto_pts.append((d["total_gb"], d["final_loss"], cid))
    pareto_pts.sort(key=lambda p: p[0])
    # Filter dominated points
    filtered = []
    min_loss = float("inf")
    for gb, loss, cid in pareto_pts:
        if loss < min_loss:
            filtered.append((gb, loss))
            min_loss = loss
    if len(filtered) >= 2:
        px, py = zip(*filtered)
        ax.plot(px, py, "--", color="gray", alpha=0.5, linewidth=1, label="Approx. Pareto front")

    ax.set_xlabel("Total Communication (GB)", fontsize=12)
    ax.set_ylabel("Final Training Loss", fontsize=12)
    ax.set_title("Figure 6: Communication–Loss Pareto Frontier", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    for fmt in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"fig6_pareto.{fmt}")
        plt.savefig(path, dpi=200, bbox_inches="tight")
    print("  Saved: fig6_pareto.png/pdf")
    plt.close()


def comm_table(results):
    """Print communication summary table."""
    print("\n" + "=" * 85)
    print("  Table: Communication Cost Summary (corrected, bytes)")
    print("=" * 85)
    print(f"  {'Exp':<4} {'Ablation':<6} {'Method':<22} {'Avg Bits':<10} {'Total (GB)':<12} {'Loss':<10} {'Comm Ratio'}")
    print("-" * 85)

    ref_total = results["C0"]["total_gb"]
    for cid, dirname, ablation, label, ver, color in EXPERIMENTS:
        d = results[cid]
        # Compute avg bits from total bytes
        n_rounds = len(d["rounds"])
        # avg_bits = total_bytes / (n_rounds * lora_params)
        # For V2: 16-bit uniform; for V3: variable
        if ver == "v2":
            avg_bits_str = {"C0": "16.0", "C1": "8.0", "C2": "4.0"}[cid]
        else:
            # Read from last log line
            import re
            log_path = os.path.join(OUTPUT_BASE, "logs", f"{cid}.log")
            avg_bits_str = "?"
            if os.path.exists(log_path):
                with open(log_path) as f:
                    content = f.read()
                m = re.findall(r"avg_bits=([0-9.]+)", content)
                if m:
                    avg_bits_str = m[-1]

        ratio = d["total_gb"] / ref_total if ref_total > 0 else 0
        loss_str = f"{d['final_loss']:.4f}" if d["final_loss"] else "N/A"
        print(f"  {cid:<4} {ablation:<6} {label:<22} {avg_bits_str:<10} {d['total_gb']:<12.2f} {loss_str:<10} {ratio:.2f}x")

    print("=" * 85)
    print("  Note: Communication = sum over all 201 rounds, all clients, one direction.")
    print("  C0 uses V2 (FP16 LoRA); C1-C2 use V2 static quantization; C3-C7 use V3.\n")


if __name__ == "__main__":
    print("Loading data...")
    results = load_data()

    print("Generating Figure 5...")
    fig5_communication_cost(results)

    print("Generating Figure 6...")
    fig6_pareto(results)

    comm_table(results)

    print(f"All outputs saved to {FIG_DIR}/")
