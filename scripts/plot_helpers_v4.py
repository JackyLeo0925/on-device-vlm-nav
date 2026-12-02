"""Quantitative 300-DPI academic figures for v4: metrics, Pareto, LoRA loss, noise robustness."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = ["G0_geom_baseline", "G1_3B_free", "G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora"]
SHORT = {
    "G0_geom_baseline": "G0: Geom\nBaseline",
    "G1_3B_free": "G1: 3B\nZero-Shot",
    "G2_3B_harness": "G2: 3B+\nHarness",
    "G3_7B_harness": "G3: 7B+\nHarness",
    "G4_3B_harness_lora": "G4: 3B+Harness\n+LoRA (Ours)",
}
COLORS = {
    "G0_geom_baseline": "#7F7F7F",
    "G1_3B_free": "#D62728",
    "G2_3B_harness": "#FF7F0E",
    "G3_7B_harness": "#1F77B4",
    "G4_3B_harness_lora": "#2CA02C",
}


def plot_metrics_comparison(summ, out_png):
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    x = np.arange(len(GROUPS))
    names = [SHORT[g] for g in GROUPS]
    cols = [COLORS[g] for g in GROUPS]

    specs = [
        (axes[0, 0], "autonomous_sr_pct", "Autonomous Success Rate (SR, %) ↑", "{:.1f}"),
        (axes[0, 1], "autonomous_spl_pct", "Autonomous SPL (%) ↑", "{:.1f}"),
        (axes[1, 0], "oracle_stop_sr_pct", "Oracle-Stop Reach Rate (<1.0m, %) ↑", "{:.1f}"),
        (axes[1, 1], "collisions_per_ep", "Collisions per Episode ↓", "{:.2f}"),
    ]
    for ax, key, title, fmt in specs:
        v_rc = [summ[g]["replicacad_unseen"][key] for g in GROUPS]
        v_cd = [summ[g]["cross_domain"][key] for g in GROUPS]
        b1 = ax.bar(x - 0.18, v_rc, 0.34, color=cols, alpha=0.92, label="ReplicaCAD Unseen (60)")
        b2 = ax.bar(x + 0.18, v_cd, 0.34, color=cols, alpha=0.48, hatch="//", edgecolor="#222", label="Cross-Domain (30)")
        top = max(max(v_rc + v_cd), 1.0)
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02, fmt.format(b.get_height()),
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(names)
        ax.set_ylim(0, top * 1.26 + (2.0 if "pct" in key else 0.5))
        ax.legend(frameon=False, fontsize=8.2)

    fig.suptitle("v4 Benchmark Comparison Across In-Domain Unseen (ReplicaCAD) & Cross-Domain Scenes (N=90)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=300); plt.close(fig)


def plot_efficiency_pareto(summ, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)
    vlm_groups = ["G1_3B_free", "G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora"]

    # Panel 1: Peak VRAM vs Overall Autonomous SR & Oracle SR
    ax = axes[0]
    p1_offsets = {
        "G0_geom_baseline": (12, -4),
        "G1_3B_free": (14, -4),
        "G2_3B_harness": (14, 14),
        "G3_7B_harness": (-108, 12),
        "G4_3B_harness_lora": (14, -8),
    }
    for g in GROUPS:
        s = summ[g]["overall"]
        vr = s["peak_vram_gb"]
        sr = s["autonomous_sr_pct"]
        osr = s["oracle_stop_sr_pct"]
        ax.scatter(vr, sr, s=160, color=COLORS[g], edgecolor="#111", zorder=5, label=SHORT[g].replace("\n", " "))
        ax.scatter(vr, osr, s=90, marker="^", color=COLORS[g], alpha=0.55, zorder=4)
        ox, oy = p1_offsets[g]
        ax.annotate(f"{SHORT[g].splitlines()[0]} (Auto {sr:.1f}%, Ora {osr:.1f}%)",
                    (vr, sr), xytext=(ox, oy), textcoords="offset points", fontsize=7.8,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#666"))
    ax.set_xlabel("Peak GPU VRAM (GB) ← Lower is Better", fontweight="bold")
    ax.set_ylabel("Overall Success Rate (%) ↑ (Circle=Auto, Tri=Oracle)", fontweight="bold")
    ax.set_title("Memory Footprint vs. Navigation Accuracy", fontweight="bold")
    ax.set_xlim(-1.0, 18.8)
    ax.set_ylim(-6, max([summ[g]["overall"]["oracle_stop_sr_pct"] for g in GROUPS] + [20]) * 1.20)

    # Panel 2: Latency vs Overall Autonomous SPL (VLM groups)
    ax = axes[1]
    p2_offsets = {
        "G1_3B_free": (-22, 12),
        "G2_3B_harness": (28, 28),
        "G3_7B_harness": (-8, 14),
        "G4_3B_harness_lora": (-18, -32),
    }
    for g in vlm_groups:
        s = summ[g]["overall"]
        lat = s["avg_latency_s"] * 1000.0
        spl = s["autonomous_spl_pct"]
        ax.scatter(lat, spl, s=170, color=COLORS[g], edgecolor="#111", zorder=5)
        ox, oy = p2_offsets[g]
        ax.annotate(f"{SHORT[g].replace(chr(10), ' ')}\n({lat:.0f} ms, SPL {spl:.1f}%)",
                    (lat, spl), xytext=(ox, oy), textcoords="offset points", ha="center", fontsize=7.8,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#666"))
    ax.set_xlabel("Avg Inference Latency (ms / step) ← Lower is Better", fontweight="bold")
    ax.set_ylabel("Overall Autonomous SPL (%) ↑", fontweight="bold")
    ax.set_title("Step Latency vs. Autonomous SPL (VLM Agents)", fontweight="bold")
    lats = [summ[g]["overall"]["avg_latency_s"] * 1000.0 for g in vlm_groups]
    spls = [summ[g]["overall"]["autonomous_spl_pct"] for g in vlm_groups]
    ax.set_xlim(min(lats) * 0.8, max(lats) * 1.2)
    ax.set_ylim(-3, max(spls + [15]) * 1.32)

    fig.suptitle("On-Device Efficiency Pareto Frontier: 3B+LoRA vs. 7B Teacher", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=300); plt.close(fig)


def plot_lora_loss_curve(log_csv_path, out_png):
    steps, tr_s, tr_l, vl_l, vl_acc, st_acc = [], [], [], [], [], []
    with open(log_csv_path) as f:
        for row in csv.DictReader(f):
            s = int(row["opt_step"])
            steps.append(s)
            vl_l.append(float(row["val_loss"]))
            vl_acc.append(float(row["val_acc_pct"]))
            st_acc.append(float(row["val_stop_acc_pct"]))
            if row["train_loss"] != "":
                tr_s.append(s)
                tr_l.append(float(row["train_loss"]))

    best_idx = int(np.argmin(vl_l))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    ax1.plot(tr_s, tr_l, "-o", color="#1F77B4", lw=1.8, ms=4, label="Train Loss")
    ax1.plot(steps, vl_l, "-s", color="#D62728", lw=2.0, ms=4.5, label="Val Loss (15 Held-Out Scenes)")
    ax1.scatter([steps[best_idx]], [vl_l[best_idx]], s=130, marker="*", color="#2CA02C", zorder=6,
                label=f"Best Val Checkpoint (step {steps[best_idx]}, loss={vl_l[best_idx]:.3f})")
    ax1.set_xlabel("Optimization Step", fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss", fontweight="bold")
    ax1.set_title("Qwen2.5-VL-3B LoRA Training & Validation Loss", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.2)

    ax2.plot(steps, vl_acc, "-o", color="#2CA02C", lw=2.0, ms=4.5, label="Val Overall Action Acc (%)")
    ax2.plot(steps, st_acc, "--^", color="#9467BD", lw=1.8, ms=4.5, label="Val Terminal STOP Acc (%)")
    ax2.set_xlabel("Optimization Step", fontweight="bold")
    ax2.set_ylabel("Validation Greedy Match (%)", fontweight="bold")
    ax2.set_ylim(-3, 105)
    ax2.set_title("Held-Out Validation Action & Autonomous STOP Accuracy", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.2)

    fig.suptitle("Stage 3 Teacher-to-Student LoRA Distillation Convergence", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=300); plt.close(fig)


def plot_noise_robustness(clean_summ, noisy_summ, out_png):
    n_groups = ["G0_geom_baseline", "G3_7B_harness", "G4_3B_harness_lora"]
    x = np.arange(len(n_groups))
    names = [SHORT[g].replace("\n", " ") for g in n_groups]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=300)

    for ax, key, title, fmt in [
        (axes[0], "autonomous_sr_pct", "Autonomous SR (%) ↑", "{:.1f}"),
        (axes[1], "oracle_stop_sr_pct", "Oracle-Stop SR (%) ↑", "{:.1f}"),
        (axes[2], "collisions_per_ep", "Collisions / Episode ↓", "{:.2f}"),
    ]:
        vc = [clean_summ[g]["replicacad_unseen"][key] for g in n_groups]
        vn = [noisy_summ[g]["replicacad_unseen"][key] for g in n_groups]
        b1 = ax.bar(x - 0.17, vc, 0.32, color=[COLORS[g] for g in n_groups], alpha=0.92, label="Clean Depth")
        b2 = ax.bar(x + 0.17, vn, 0.32, color=[COLORS[g] for g in n_groups], alpha=0.45, hatch="xx", edgecolor="#222", label="Noisy Depth (σ=0.05m + 10% Drop)")
        top = max(vc + vn + [1.0])
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02, fmt.format(b.get_height()),
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=10, fontsize=8.5)
        ax.set_ylim(0, top * 1.28 + 1.0)
        ax.legend(frameon=False, fontsize=7.8)

    fig.suptitle("Depth Sensor Noise Stress Test on 60 ReplicaCAD Unseen Episodes", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=300); plt.close(fig)
