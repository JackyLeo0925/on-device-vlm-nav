"""v11 Report & 300-DPI Figure Generator:
  - Part A: Online Step-DPO vs Online SFT (DAgger) -> v11_online_sft_vs_dpo.csv
  - Part B: Replay Strategy Ablation (270 pairs)   -> v11_replay_ablation.csv
  - Part C: NLL Coef Sweep + Reference-KL Control  -> v11_nll_kl_ablation.csv
  - Part D: 5-Seed Systemic Stability (O7/O7a/A1)  -> v11_5seed_comparison.csv
  - Part E: 100-Pair Label Quality Audit           -> v11_label_quality_audit.json
  - 2 300-DPI Figures:
      1) figures/v11_mechanism_ablations.png
      2) figures/v11_5seed_systemic_collapse.png
  - Full Report: report_v11_ablations.md
"""
import csv
import json
import os
import sys
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V11 = os.path.join(ROOT, "results", "v11_mechanism_ablations")
FIG_DIR = os.path.join(OUT_V11, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_overall(path):
    return json.load(open(path))["overall"]


def fmt_row(name, desc, m):
    return {
        "Group": name,
        "Description": desc,
        "Auto_SR_pct": m["autonomous_sr_pct"],
        "Auto_SPL_pct": m["autonomous_spl_pct"],
        "Oracle_SR_pct": m["oracle_stop_sr_pct"],
        "Soft_SPL_pct": m["soft_spl_pct"],
        "Final_DTG_m": m["mean_final_dtg_m"],
        "Collisions_per_ep": m["collisions_per_ep"],
        "Premature_Stop_pct": m["premature_stop_pct"],
    }


def main():
    v11_e = lambda g: load_overall(os.path.join(OUT_V11, "eval", g, "summary.json"))
    o7_42 = load_overall(os.path.join(OUT_V6, "eval", "O7_online_dpo_r2", "summary.json"))
    o7_123 = load_overall(os.path.join(OUT_V8, "rcad_eval", "O7_seed123", "summary.json"))
    o7_2026 = load_overall(os.path.join(OUT_V8, "rcad_eval", "O7_seed2026", "summary.json"))
    o7a_42_v6 = load_overall(os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "summary.json"))
    o7a_42_matched = load_overall(os.path.join(OUT_V8, "rcad_eval", "O7a_matched_steps", "summary.json"))
    a1_42 = load_overall(os.path.join(OUT_V8, "rcad_eval", "A1_no_nll_anchor", "summary.json"))

    # =========================================================================
    # PART A: Online DPO vs Online SFT (DAgger)
    # =========================================================================
    part_a = [
        fmt_row("O7_online_dpo_r2", "Online Step-DPO + Replay + NLL (Ours)", o7_42),
        fmt_row("S1_online_sft_cum", "Online SFT (DAgger) on R1 U R2 Replay (y_chosen only)", v11_e("S1_online_sft_cum")),
        fmt_row("S2_online_sft_r2_noreplay", "Online SFT (DAgger) on R2-only (No Replay)", v11_e("S2_online_sft_r2_noreplay")),
        fmt_row("O7a_matched_steps", "Online Step-DPO on R2-only (No Replay, matched lr=1.5e-5)", o7a_42_matched),
        fmt_row("O7a_r2_noreplay_v6", "Online Step-DPO on R2-only (No Replay, v6 lr=3e-5)", o7a_42_v6),
    ]
    with open(os.path.join(OUT_V11, "v11_online_sft_vs_dpo.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(part_a[0].keys()))
        w.writeheader()
        w.writerows(part_a)

    # =========================================================================
    # PART B: Replay Strategy Ablation (fixed 270 pairs, 68 steps)
    # =========================================================================
    part_b = [
        fmt_row("O7_cum_failure_replay", "Cumulative Failure Replay (Full Ours, 270 pairs)", o7_42),
        fmt_row("R1_random_replay", "R2 + 47 Random Offline Pairs (Non-Failure Replay)", v11_e("R1_random_replay")),
        fmt_row("R2_fp_only_replay", "R2 + 47 R1 FP_STOP Pairs Only", v11_e("R2_fp_only_replay")),
        fmt_row("R3_fn_only_replay", "R2 + 33 R1 FN_STOP Pairs Only (No R1 FP_STOP)", v11_e("R3_fn_only_replay")),
        fmt_row("R4_balanced_replay", "1:1:1 Class-Balanced Replay (90 FP / 90 FN / 90 COLL)", v11_e("R4_balanced_replay")),
        fmt_row("O7a_no_replay_matched", "No Replay (R2-only, matched lr=1.5e-5)", o7a_42_matched),
    ]
    with open(os.path.join(OUT_V11, "v11_replay_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(part_b[0].keys()))
        w.writeheader()
        w.writerows(part_b)

    # =========================================================================
    # PART C: Chosen-Action NLL Sweep + Reference-KL Control
    # =========================================================================
    part_c = [
        fmt_row("A1_nll_0.00", "Pure DPO (lambda_NLL = 0.00)", a1_42),
        fmt_row("N1_nll_0.01", "DPO + Chosen-Action NLL (lambda_NLL = 0.01)", v11_e("N1_nll_001")),
        fmt_row("N2_nll_0.05", "DPO + Chosen-Action NLL (lambda_NLL = 0.05)", v11_e("N2_nll_005")),
        fmt_row("O7_nll_0.10", "DPO + Chosen-Action NLL (lambda_NLL = 0.10, Ours)", o7_42),
        fmt_row("N3_nll_0.20", "DPO + Chosen-Action NLL (lambda_NLL = 0.20)", v11_e("N3_nll_020")),
        fmt_row("N4_nll_0.50", "DPO + Chosen-Action NLL (lambda_NLL = 0.50)", v11_e("N4_nll_050")),
        fmt_row("K1_ref_kl_0.10", "DPO + Reference-KL Reg (lambda_KL = 0.10, no NLL)", v11_e("K1_ref_kl_reg")),
    ]
    with open(os.path.join(OUT_V11, "v11_nll_kl_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(part_c[0].keys()))
        w.writeheader()
        w.writerows(part_c)

    # =========================================================================
    # PART D: 5-Seed Systemic Stability (seeds = 42, 123, 2026, 7, 999)
    # =========================================================================
    seeds = [42, 123, 2026, 7, 999]
    arms = {
        "O7_Full": [o7_42, o7_123, o7_2026, v11_e("O7_seed7"), v11_e("O7_seed999")],
        "O7a_NoReplay": [o7a_42_matched, v11_e("O7a_seed123"), v11_e("O7a_seed2026"), v11_e("O7a_seed7"), v11_e("O7a_seed999")],
        "A1_NoNLL": [a1_42, v11_e("A1_seed123"), v11_e("A1_seed2026"), v11_e("A1_seed7"), v11_e("A1_seed999")],
    }
    seed_rows = []
    arm_stats = {}
    for arm_name, ms in arms.items():
        for sd, m in zip(seeds, ms):
            seed_rows.append({
                "Arm": arm_name, "Seed": sd,
                "Auto_SR_pct": m["autonomous_sr_pct"],
                "Auto_SPL_pct": m["autonomous_spl_pct"],
                "Oracle_SR_pct": m["oracle_stop_sr_pct"],
                "Premature_Stop_pct": m["premature_stop_pct"],
            })
        srs = np.array([m["autonomous_sr_pct"] for m in ms])
        spls = np.array([m["autonomous_spl_pct"] for m in ms])
        oras = np.array([m["oracle_stop_sr_pct"] for m in ms])
        prems = np.array([m["premature_stop_pct"] for m in ms])
        arm_stats[arm_name] = {
            "sr": (float(srs.mean()), float(srs.std(ddof=1)), srs.tolist()),
            "spl": (float(spls.mean()), float(spls.std(ddof=1)), spls.tolist()),
            "ora": (float(oras.mean()), float(oras.std(ddof=1)), oras.tolist()),
            "prem": (float(prems.mean()), float(prems.std(ddof=1)), prems.tolist()),
        }
        seed_rows.append({
            "Arm": arm_name, "Seed": "Mean+-Std",
            "Auto_SR_pct": f"{srs.mean():.2f} ± {srs.std(ddof=1):.2f}",
            "Auto_SPL_pct": f"{spls.mean():.2f} ± {spls.std(ddof=1):.2f}",
            "Oracle_SR_pct": f"{oras.mean():.2f} ± {oras.std(ddof=1):.2f}",
            "Premature_Stop_pct": f"{prems.mean():.2f} ± {prems.std(ddof=1):.2f}",
        })

    with open(os.path.join(OUT_V11, "v11_5seed_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    # Cross-seed paired tests (paired t-test & Wilcoxon across 5 seeds)
    o7_srs = np.array(arm_stats["O7_Full"]["sr"][2])
    o7a_srs = np.array(arm_stats["O7a_NoReplay"]["sr"][2])
    a1_srs = np.array(arm_stats["A1_NoNLL"]["sr"][2])
    t_o7a, p_t_o7a = ttest_rel(o7_srs, o7a_srs)
    t_a1, p_t_a1 = ttest_rel(o7_srs, a1_srs)
    _, p_w_o7a = wilcoxon(o7_srs - o7a_srs)
    _, p_w_a1 = wilcoxon(o7_srs - a1_srs)

    # =========================================================================
    # FIGURE 1 (300 DPI): v11_mechanism_ablations.png (3-panel)
    # =========================================================================
    plt.rcParams.update({"font.size": 10.0, "axes.edgecolor": "#333333"})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel (a): Online DPO vs Online SFT (DAgger)
    a_lbls = ["O7: DPO\n+Replay\n(Ours)", "S1: SFT\n+Replay\n(DAgger)", "S2: SFT\nNo-Rep", "O7a: DPO\nNo-Rep"]
    a_rows = [part_a[0], part_a[1], part_a[2], part_a[3]]
    xa = np.arange(len(a_lbls))
    wa = 0.27
    b1 = ax1.bar(xa - wa, [r["Auto_SR_pct"] for r in a_rows], width=wa, color="#2ca02c", edgecolor="#222", linewidth=0.6, label="Auto SR (%)")
    b2 = ax1.bar(xa, [r["Auto_SPL_pct"] for r in a_rows], width=wa, color="#1f77b4", edgecolor="#222", linewidth=0.6, label="Auto SPL (%)")
    b3 = ax1.bar(xa + wa, [r["Premature_Stop_pct"] for r in a_rows], width=wa, color="#d62728", edgecolor="#222", linewidth=0.6, label="PremStop (%) ↓")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_title("(a) Online DPO vs. Online SFT (DAgger)", fontweight="bold", pad=10)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(a_lbls, fontsize=8.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True)

    # Panel (b): Replay Strategy Ablation
    b_lbls = ["Full\nCumul.", "R1\nRand.", "R2\nFP-Only", "R3\nFN-Only", "R4\n1:1:1", "O7a\nNone"]
    xb = np.arange(len(b_lbls))
    wb = 0.35
    bsr = ax2.bar(xb - wb / 2, [r["Auto_SR_pct"] for r in part_b], width=wb, color="#2ca02c", edgecolor="#222", linewidth=0.6, label="Auto SR (%)")
    bpr = ax2.bar(xb + wb / 2, [r["Premature_Stop_pct"] for r in part_b], width=wb, color="#d62728", edgecolor="#222", linewidth=0.6, label="PremStop (%) ↓")
    for bars in (bsr, bpr):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_title("(b) Replay Strategy Ablation (270 Pairs)", fontweight="bold", pad=10)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_lbls, fontsize=8.3)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)

    # Panel (c): NLL Coef Sweep + Reference-KL Reference Line
    nll_pts = part_c[:6]
    kl_pt = part_c[6]
    xc = np.arange(len(nll_pts))
    nll_lbls = ["0.00\n(A1)", "0.01", "0.05", "0.10\n(Ours)", "0.20", "0.50"]
    ys_sr = [r["Auto_SR_pct"] for r in nll_pts]
    ys_ora = [r["Oracle_SR_pct"] for r in nll_pts]
    ax3.plot(xc, ys_sr, marker="o", linewidth=2.6, markersize=7.5, color="#2ca02c", label="DPO + Chosen-NLL (Auto SR)")
    ax3.plot(xc, ys_ora, marker="s", linewidth=1.8, linestyle="--", markersize=6, color="#1f77b4", alpha=0.75, label="DPO + Chosen-NLL (Oracle SR)")
    ax3.axhline(kl_pt["Auto_SR_pct"], color="#9467bd", linestyle=":", linewidth=2.2,
                label=f"K1: DPO + Ref-KL (0.1) = {kl_pt['Auto_SR_pct']:.1f}%")
    for x, y in zip(xc, ys_sr):
        ax3.text(x, y + 2.3, f"{y:.1f}", ha="center", fontsize=8.0, fontweight="bold", color="#2ca02c")
    ax3.set_title("(c) Chosen-Action NLL Sweep vs. Ref-KL", fontweight="bold", pad=10)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(nll_lbls, fontsize=8.5)
    ax3.set_xlabel("Chosen-Action NLL Weight (λ_NLL)")
    ax3.set_ylim(0, 108)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower center", fontsize=7.6, frameon=True)

    fig.suptitle("v11 Mechanism Ablations on Unseen ReplicaCAD ObjectNav (N=60, Merged 3B)", fontsize=12.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f1 = os.path.join(FIG_DIR, "v11_mechanism_ablations.png")
    plt.savefig(f1, dpi=300)
    plt.close()
    print("Saved", f1)

    # =========================================================================
    # FIGURE 2 (300 DPI): v11_5seed_systemic_collapse.png
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    arm_keys = ["O7_Full", "A1_NoNLL", "O7a_NoReplay"]
    arm_lbls = ["Full Ours\n(O7: Replay+NLL)", "w/o Chosen-NLL\n(A1: Under-Stop)", "w/o Replay\n(O7a: Over-Stop)"]
    arm_cols = ["#2ca02c", "#9467bd", "#d62728"]

    # Panel (a): 5-Seed Auto SR & Auto SPL Mean +- Std + Scatter
    x5 = np.arange(3)
    w5 = 0.34
    sr_means = [arm_stats[k]["sr"][0] for k in arm_keys]
    sr_stds = [arm_stats[k]["sr"][1] for k in arm_keys]
    spl_means = [arm_stats[k]["spl"][0] for k in arm_keys]
    spl_stds = [arm_stats[k]["spl"][1] for k in arm_keys]

    ax1.bar(x5 - w5 / 2, sr_means, yerr=sr_stds, capsize=5, width=w5, color=arm_cols, alpha=0.88, edgecolor="#222", linewidth=0.8, label="Auto SR (%)")
    ax1.bar(x5 + w5 / 2, spl_means, yerr=spl_stds, capsize=5, width=w5, color=arm_cols, alpha=0.45, edgecolor="#222", linewidth=0.8, hatch="//", label="Auto SPL (%)")
    for i, k in enumerate(arm_keys):
        pts_sr = arm_stats[k]["sr"][2]
        pts_spl = arm_stats[k]["spl"][2]
        jitter = np.linspace(-0.08, 0.08, 5)
        ax1.scatter(i - w5 / 2 + jitter, pts_sr, color="#111", s=22, zorder=5)
        ax1.scatter(i + w5 / 2 + jitter, pts_spl, color="#111", s=22, zorder=5)
        ax1.text(i - w5 / 2, sr_means[i] + sr_stds[i] + 2.5, f"{sr_means[i]:.1f}±{sr_stds[i]:.1f}", ha="center", fontsize=8.2, fontweight="bold")
        ax1.text(i + w5 / 2, spl_means[i] + spl_stds[i] + 2.5, f"{spl_means[i]:.1f}±{spl_stds[i]:.1f}", ha="center", fontsize=8.0)

    ax1.set_title("(a) 5-Seed Auto SR & SPL (seeds=42,123,2026,7,999)", fontweight="bold", pad=10)
    ax1.set_xticks(x5)
    ax1.set_xticklabels(arm_lbls)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 92)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel (b): 5-Seed Oracle SR vs Premature Stop (reveals bidirectional collapse across all 5 seeds!)
    ora_means = [arm_stats[k]["ora"][0] for k in arm_keys]
    ora_stds = [arm_stats[k]["ora"][1] for k in arm_keys]
    prem_means = [arm_stats[k]["prem"][0] for k in arm_keys]
    prem_stds = [arm_stats[k]["prem"][1] for k in arm_keys]

    ax2.bar(x5 - w5 / 2, ora_means, yerr=ora_stds, capsize=5, width=w5, color="#ff7f0e", alpha=0.85, edgecolor="#222", linewidth=0.8, label="Oracle SR (%) ↑")
    ax2.bar(x5 + w5 / 2, prem_means, yerr=prem_stds, capsize=5, width=w5, color="#d62728", alpha=0.85, edgecolor="#222", linewidth=0.8, label="Premature Stop (%) ↓")
    for i, k in enumerate(arm_keys):
        jitter = np.linspace(-0.08, 0.08, 5)
        ax2.scatter(i - w5 / 2 + jitter, arm_stats[k]["ora"][2], color="#111", s=22, zorder=5)
        ax2.scatter(i + w5 / 2 + jitter, arm_stats[k]["prem"][2], color="#111", s=22, zorder=5)
        ax2.text(i - w5 / 2, ora_means[i] + ora_stds[i] + 2.5, f"{ora_means[i]:.1f}±{ora_stds[i]:.1f}", ha="center", fontsize=8.2, fontweight="bold")
        ax2.text(i + w5 / 2, prem_means[i] + prem_stds[i] + 2.5, f"{prem_means[i]:.1f}±{prem_stds[i]:.1f}", ha="center", fontsize=8.2, fontweight="bold")

    ax2.set_title("(b) 5-Seed Reachability vs. Premature Stop", fontweight="bold", pad=10)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(arm_lbls)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=True)

    fig.suptitle(f"v11 Part D: 5-Seed Systemic Stability (Paired t-test: O7 vs O7a p={p_t_o7a:.4f}, O7 vs A1 p={p_t_a1:.4f})", fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = os.path.join(FIG_DIR, "v11_5seed_systemic_collapse.png")
    plt.savefig(f2, dpi=300)
    plt.close()
    print("Saved", f2)

    # =========================================================================
    # REPORT: report_v11_ablations.md
    # =========================================================================
    audit = json.load(open(os.path.join(OUT_V11, "v11_label_quality_audit.json")))
    lines = [
        "# v11 Report: Core Mechanism Ablations, Replay Strategies, NLL vs. Ref-KL & 5-Seed Systemic Stability",
        "",
        "## Part A: Online Step-DPO vs. Online SFT (DAgger) (`seed=42`, ReplicaCAD N=60)",
        "",
        "| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in part_a:
        lines.append(
            f"| `{r['Group']}` | {r['Description']} | **{r['Auto_SR_pct']:.2f}%** | {r['Auto_SPL_pct']:.2f}% | "
            f"{r['Oracle_SR_pct']:.2f}% | {r['Soft_SPL_pct']:.2f}% | {r['Final_DTG_m']:.2f} | {r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Part B: Replay Strategy Ablation (Fixed 270 Pairs / 68 Steps, `seed=42`)",
        "",
        "| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in part_b:
        lines.append(
            f"| `{r['Group']}` | {r['Description']} | **{r['Auto_SR_pct']:.2f}%** | {r['Auto_SPL_pct']:.2f}% | "
            f"{r['Oracle_SR_pct']:.2f}% | {r['Soft_SPL_pct']:.2f}% | {r['Final_DTG_m']:.2f} | {r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Part C: Chosen-Action NLL Coefficient Sweep & Reference-KL Regularization (`seed=42`)",
        "",
        "| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in part_c:
        lines.append(
            f"| `{r['Group']}` | {r['Description']} | **{r['Auto_SR_pct']:.2f}%** | {r['Auto_SPL_pct']:.2f}% | "
            f"{r['Oracle_SR_pct']:.2f}% | {r['Soft_SPL_pct']:.2f}% | {r['Final_DTG_m']:.2f} | {r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Part D: 5-Seed Systemic Stability (`seeds = 42, 123, 2026, 7, 999`)",
        "",
        "| Arm | Auto SR (Mean ± Std) | Auto SPL (Mean ± Std) | Oracle SR (Mean ± Std) | PremStop (Mean ± Std) | Per-Seed Auto SR (%) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k in arm_keys:
        s = arm_stats[k]
        pts = ", ".join(f"{v:.1f}" for v in s["sr"][2])
        lines.append(
            f"| `{k}` | **{s['sr'][0]:.2f} ± {s['sr'][1]:.2f}%** | {s['spl'][0]:.2f} ± {s['spl'][1]:.2f}% | "
            f"{s['ora'][0]:.2f} ± {s['ora'][1]:.2f}% | {s['prem'][0]:.2f} ± {s['prem'][1]:.2f}% | `[{pts}]` |"
        )
    lines += [
        "",
        f"- **Cross-Seed Paired Tests (N=5 seeds)**: `O7` vs `O7a` paired `t = {t_o7a:.2f}` (`p = {p_t_o7a:.6f}`, Wilcoxon `p = {p_w_o7a:.4f}`); "
        f"`O7` vs `A1` paired `t = {t_a1:.2f}` (`p = {p_t_a1:.6f}`, Wilcoxon `p = {p_w_a1:.4f}`).",
        "",
        "## Part E: 100-Pair Privileged Counterfactual Label Quality Audit (`v11_label_quality_audit.json`)",
        "",
        f"- **Overall (N=100, `seed=42`)**: Strictly Clean = **{audit['overall']['strictly_clean_pct']}%**, "
        f"Near-Boundary Ambiguous (`0.35–0.60m`) = **{audit['overall']['boundary_ambiguous_pct']}%**, "
        f"Hard Conflict / Invalid = **{audit['overall']['conflict_or_invalid_pct']}%**.",
    ]
    for ft, d in audit["by_failure_type"].items():
        lines.append(f"  - `{ft}` (N={d['total']}): clean={d['clean_valid']}, boundary_ambiguous={d['boundary_ambiguous']}, conflict={d['conflict_or_invalid']}")

    rep_path = os.path.join(OUT_V11, "report_v11_ablations.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved", rep_path)


if __name__ == "__main__":
    main()
