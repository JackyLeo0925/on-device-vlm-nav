"""v10 Mechanism Plots & Comprehensive Report:
  - Merges 6-model probe parts -> probe_stop_probs.csv
  - Computes v10_stop_metrics.csv (P(STOP) by distance, ECE, Brier Score, Probe STOP P/R/F1 + Rollout 60-ep STOP P/R/F1)
  - Generates 3 publication-grade 300-DPI figures:
      1) figures/v10_stop_prob_vs_distance.png
      2) figures/v10_stop_calibration_prf.png
      3) figures/v10_round_transition.png
  - Writes report_v10_mechanism.md combining Part A (STOP boundary mechanism) & Part B (Cluster Bootstrap, LOHO, Holm).
"""
import csv
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V10 = os.path.join(ROOT, "results", "v10_mechanism_stats")
FIG_DIR = os.path.join(OUT_V10, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

MODELS = [
    "O4_sft_v5",
    "O5_offline_dpo",
    "O6_online_dpo_r1",
    "O7_online_dpo_r2",
    "O7a_r2_noreplay",
    "A1_no_nll_anchor",
]
SHORT_LABELS = {
    "O4_sft_v5": "O4: SFT (v5)",
    "O5_offline_dpo": "O5: Offline DPO",
    "O6_online_dpo_r1": "O6: Online DPO R1",
    "O7_online_dpo_r2": "O7: Online DPO R2+Replay (Ours)",
    "O7a_r2_noreplay": "O7a: R2 w/o Replay (Over-Stop)",
    "A1_no_nll_anchor": "A1: R2 w/o NLL Anchor (Under-Stop)",
}
COLORS = {
    "O4_sft_v5": "#1f77b4",
    "O5_offline_dpo": "#ff7f0e",
    "O6_online_dpo_r1": "#17becf",
    "O7_online_dpo_r2": "#2ca02c",
    "O7a_r2_noreplay": "#d62728",
    "A1_no_nll_anchor": "#9467bd",
}
BIN_LABELS = ["[0, 0.35m]\n(True Stop)", "(0.35, 1m]", "(1, 2m]", "(2, 4m]", "(4, 6m]", "> 6.0m"]


def compute_ece_brier(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs, bin_accs, bin_cnts = [], [], []
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            m = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            conf = float(p[m].mean())
            acc = float(y[m].mean())
            ece += (cnt / len(p)) * abs(acc - conf)
            bin_confs.append(conf)
            bin_accs.append(acc)
            bin_cnts.append(cnt)
    return round(ece, 4), round(brier, 4), bin_confs, bin_accs


def prf(y_true, y_pred):
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(100.0 * prec, 2), round(100.0 * rec, 2), round(100.0 * f1, 2), tp, fp, fn


def load_rollout_stop_prf():
    """Compute actual 60-ep closed-loop Rollout STOP Precision/Recall/F1 for all 6 models."""
    out = {}
    # Load v6_per_episode.csv for O4, O5, O6, O7
    v6_rows = list(csv.DictReader(open(os.path.join(OUT_V6, "v6_per_episode.csv"))))
    for g in ("O4_sft_v5", "O5_offline_dpo", "O6_online_dpo_r1", "O7_online_dpo_r2"):
        sub = [r for r in v6_rows if r["Group"] == g]
        tp = sum(1 for r in sub if int(r["Auto_Success"]) == 1)
        fp = sum(1 for r in sub if int(r["Premature_Stop"]) == 1)
        fn = sum(1 for r in sub if int(r["Oracle_Success"]) == 1 and int(r["Auto_Success"]) == 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[g] = (round(100 * prec, 2), round(100 * rec, 2), round(100 * f1, 2))
    for g, path in [
        ("O7a_r2_noreplay", os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "episodes_results.json")),
        ("A1_no_nll_anchor", os.path.join(OUT_V8, "rcad_eval", "A1_no_nll_anchor", "summary.json")),
    ]:
        data = json.load(open(path))
        eps = data["results"] if isinstance(data, dict) else data
        tp = sum(1 for r in eps if int(r["autonomous_success"]) == 1)
        fp = sum(1 for r in eps if int(r["premature_stop"]) == 1)
        fn = sum(1 for r in eps if int(r["oracle_stop_success"]) == 1 and int(r["autonomous_success"]) == 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[g] = (round(100 * prec, 2), round(100 * rec, 2), round(100 * f1, 2))
    return out


def main():
    # 1. Merge 6 per-model probe CSVs -> probe_stop_probs.csv
    all_rows = []
    by_model = {}
    for m in MODELS:
        p = os.path.join(OUT_V10, f"probe_part_{m}.csv")
        rows = list(csv.DictReader(open(p)))
        by_model[m] = rows
        all_rows.extend(rows)

    merged_csv = os.path.join(OUT_V10, "probe_stop_probs.csv")
    with open(merged_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Merged {len(all_rows)} probe rows -> {merged_csv}")

    # 2. Compute v10_stop_metrics.csv
    rollout_prf = load_rollout_stop_prf()
    metrics_rows = []
    cal_curves = {}
    bin_stats = {m: {} for m in MODELS}

    for m in MODELS:
        rows = by_model[m]
        p_all = np.array([float(r["p_stop"]) for r in rows])
        y_all = np.array([int(r["y_true_stop"]) for r in rows])
        pred_all = np.array([int(r["pred_stop"]) for r in rows])
        bins_all = np.array([int(r["dist_bin"]) for r in rows])
        dtg_all = np.array([float(r["geodesic_dist"]) for r in rows])

        for b in range(6):
            pb = p_all[bins_all == b]
            mu = float(pb.mean())
            se = float(pb.std(ddof=1) / np.sqrt(max(len(pb), 1)))
            bin_stats[m][b] = (mu, 1.96 * se)

        p_true_stop = float(p_all[bins_all == 0].mean())
        p_near = float(p_all[bins_all == 1].mean())
        p_far = float(p_all[dtg_all > 2.0].mean())
        ece, brier, bconfs, baccs = compute_ece_brier(p_all, y_all, n_bins=10)
        cal_curves[m] = (bconfs, baccs, ece, brier)
        p_pr, p_rc, p_f1, tp, fp, fn = prf(y_all, pred_all)
        r_pr, r_rc, r_f1 = rollout_prf[m]

        metrics_rows.append({
            "Model": m,
            "Mean_P_Stop_Bin0_TrueStop": round(p_true_stop, 4),
            "Mean_P_Stop_Bin1_Near": round(p_near, 4),
            "Mean_P_Stop_Far_gt2m": round(p_far, 4),
            "Contrast_Gap_Bin0_minus_Far": round(p_true_stop - p_far, 4),
            "ECE": ece,
            "Brier_Score": brier,
            "Probe_Precision_pct": p_pr,
            "Probe_Recall_pct": p_rc,
            "Probe_F1_pct": p_f1,
            "Rollout60_Precision_pct": r_pr,
            "Rollout60_Recall_pct": r_rc,
            "Rollout60_F1_pct": r_f1,
        })

    metrics_csv = os.path.join(OUT_V10, "v10_stop_metrics.csv")
    with open(metrics_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader()
        w.writerows(metrics_rows)
    print(f"Saved {metrics_csv}")

    # =========================================================================
    # FIGURE 1 (300 DPI): v10_stop_prob_vs_distance.png
    # =========================================================================
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#333333"})
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    xs = np.arange(6)
    styles = {
        "O4_sft_v5": ("--", "o", 1.9),
        "O5_offline_dpo": ("--", "s", 1.9),
        "O6_online_dpo_r1": ("-.", "^", 2.0),
        "O7_online_dpo_r2": ("-", "*", 3.0),
        "O7a_r2_noreplay": ("-", "D", 2.3),
        "A1_no_nll_anchor": ("-", "v", 2.3),
    }
    for m in MODELS:
        ls, mk, lw = styles[m]
        mus = np.array([bin_stats[m][b][0] for b in range(6)])
        cis = np.array([bin_stats[m][b][1] for b in range(6)])
        ms = 10 if m == "O7_online_dpo_r2" else 6.5
        ax.plot(xs, mus, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, color=COLORS[m], label=SHORT_LABELS[m])
        ax.fill_between(xs, np.clip(mus - cis, 0, 1), np.clip(mus + cis, 0, 1), color=COLORS[m], alpha=0.12)

    ax.axvline(0.5, color="#444444", linestyle=":", linewidth=1.4, alpha=0.8)
    ax.text(0.54, 0.92, "Decision Boundary\n(True Stop ← | → Explore)", fontsize=9.0, color="#333333", va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_ylabel("Mean P(STOP | x)  (± 95% CI)")
    ax.set_xlabel("Geodesic Distance to Target Object (Fixed Closed-Loop Probe States, N=720)")
    ax.set_title("Direct Measurement of STOP Decision Boundary & Bidirectional Collapse Across 6 Policies", fontweight="bold", pad=12)
    ax.set_ylim(-0.02, 1.03)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    plt.tight_layout()
    f1 = os.path.join(FIG_DIR, "v10_stop_prob_vs_distance.png")
    plt.savefig(f1, dpi=300)
    plt.close()
    print("Saved", f1)

    # =========================================================================
    # FIGURE 2 (300 DPI): v10_stop_calibration_prf.png
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Perfect Calibration")
    for m in MODELS:
        bconfs, baccs, ece, brier = cal_curves[m]
        lw = 2.8 if m == "O7_online_dpo_r2" else 1.8
        mk = "*" if m == "O7_online_dpo_r2" else "o"
        ms = 9 if m == "O7_online_dpo_r2" else 5.5
        ax1.plot(bconfs, baccs, marker=mk, linewidth=lw, markersize=ms, color=COLORS[m],
                 label=f"{SHORT_LABELS[m].split(':')[0]} (ECE={ece:.3f}, Brier={brier:.3f})")
    ax1.set_title("(a) Reliability Calibration Diagram (N=720 Probes)", fontweight="bold", pad=10)
    ax1.set_xlabel("Predicted P(STOP | x)")
    ax1.set_ylabel("Empirical True-Stop Frequency")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel (b): Probe STOP Precision / Recall / F1
    x2 = np.arange(len(MODELS))
    w = 0.25
    precs = [r["Probe_Precision_pct"] for r in metrics_rows]
    recs = [r["Probe_Recall_pct"] for r in metrics_rows]
    f1s = [r["Probe_F1_pct"] for r in metrics_rows]
    b1 = ax2.bar(x2 - w, precs, width=w, color="#1f77b4", edgecolor="#222", linewidth=0.6, label="Precision (%)")
    b2 = ax2.bar(x2, recs, width=w, color="#ff7f0e", edgecolor="#222", linewidth=0.6, label="Recall (%)")
    b3 = ax2.bar(x2 + w, f1s, width=w, color="#2ca02c", edgecolor="#222", linewidth=0.6, label="F1 Score (%)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_title("(b) STOP Precision / Recall / F1 on Fixed Probe States", fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["O4\nSFT", "O5\nOff-DPO", "O6\nOnl-R1", "O7\nOurs R2", "O7a\nNo-Rep", "A1\nNo-NLL"])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    fig.suptitle("v10 Part A: STOP Probability Calibration (ECE / Brier) & Classification Accuracy", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = os.path.join(FIG_DIR, "v10_stop_calibration_prf.png")
    plt.savefig(f2, dpi=300)
    plt.close()
    print("Saved", f2)

    # =========================================================================
    # FIGURE 3 (300 DPI): v10_round_transition.png
    # =========================================================================
    m_map = {r["Model"]: r for r in metrics_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    stages = [0, 1, 2]
    stage_lbls = ["Round 0\n(O4: SFT)", "Round 1\n(O6: Online DPO R1)", "Round 2\n(Final Policies)"]

    for ax, key, title, ylim_hi in [
        (ax1, "Mean_P_Stop_Bin0_TrueStop", "(a) True-Stop States [0, 0.35m] — Higher is Better ↑", 1.05),
        (ax2, "Mean_P_Stop_Far_gt2m", "(b) Far-Explore States (> 2.0m) — Lower is Better ↓", 0.65),
    ]:
        # Main trunk O4 -> O6 -> O7
        y_main = [m_map["O4_sft_v5"][key], m_map["O6_online_dpo_r1"][key], m_map["O7_online_dpo_r2"][key]]
        ax.plot(stages, y_main, marker="*", markersize=11, linewidth=3.0, color="#2ca02c", label="O4 → O6 → O7 (Full Replay + NLL)")
        # Divergence branch O6 -> O7a (No Replay)
        y_o7a = [m_map["O6_online_dpo_r1"][key], m_map["O7a_r2_noreplay"][key]]
        ax.plot([1, 2], y_o7a, marker="D", markersize=8, linewidth=2.3, linestyle="--", color="#d62728", label="O6 → O7a (w/o Replay: Over-Stop Drift)")
        # Divergence branch O6 -> A1 (No NLL)
        y_a1 = [m_map["O6_online_dpo_r1"][key], m_map["A1_no_nll_anchor"][key]]
        ax.plot([1, 2], y_a1, marker="v", markersize=8, linewidth=2.3, linestyle=":", color="#9467bd", label="O6 → A1 (w/o NLL: Under-Stop Drift)")

        # Clean annotations with non-overlapping offsets
        ax.text(0, y_main[0] + 0.03, f"O4: {y_main[0]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#1f77b4")
        ax.text(1, y_main[1] + 0.03, f"O6: {y_main[1]:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#17becf")
        ax.text(2.05, y_main[2], f"O7: {y_main[2]:.3f}", ha="left", va="center", fontsize=9.0, fontweight="bold", color="#2ca02c")
        ax.text(2.05, y_o7a[1], f"O7a: {y_o7a[1]:.3f}", ha="left", va="center", fontsize=9.0, fontweight="bold", color="#d62728")
        ax.text(2.05, y_a1[1], f"A1: {y_a1[1]:.3f}", ha="left", va="center", fontsize=9.0, fontweight="bold", color="#9467bd")

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(stages)
        ax.set_xticklabels(stage_lbls)
        ax.set_xlim(-0.25, 2.55)
        ax.set_ylim(-0.02, ylim_hi)
        ax.set_ylabel("Mean P(STOP | x)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left" if "Far" in title else "lower left", fontsize=8.2, frameon=True)

    fig.suptitle("v10 Part A: Cross-Round P(STOP | x) Evolution on Identical Fixed States — Bidirectional Instability", fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f3 = os.path.join(FIG_DIR, "v10_round_transition.png")
    plt.savefig(f3, dpi=300)
    plt.close()
    print("Saved", f3)

    # =========================================================================
    # REPORT: report_v10_mechanism.md
    # =========================================================================
    boot_rows = list(csv.DictReader(open(os.path.join(OUT_V10, "v10_house_bootstrap.csv"))))
    holm_rows = list(csv.DictReader(open(os.path.join(OUT_V10, "v10_holm_corrected_tests.csv"))))
    rob = json.load(open(os.path.join(OUT_V10, "v10_house_robustness.json")))

    lines = [
        "# v10 Report: STOP Decision-Boundary Mechanism Proof & House-Level Statistical Strengthening",
        "",
        "## Part A: Direct STOP Probability Measurement on Fixed Closed-Loop Probe States (N=720, 120/Bin)",
        "",
        "| Model | P(STOP) `[0,0.35m]` ↑ | P(STOP) `(0.35,1m]` | P(STOP) `>2.0m` ↓ | Contrast Gap ↑ | ECE ↓ | Brier ↓ | Probe P / R / F1 (%) | Rollout-60 P / R / F1 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics_rows:
        lines.append(
            f"| `{r['Model']}` | **{r['Mean_P_Stop_Bin0_TrueStop']:.4f}** | {r['Mean_P_Stop_Bin1_Near']:.4f} | "
            f"**{r['Mean_P_Stop_Far_gt2m']:.4f}** | {r['Contrast_Gap_Bin0_minus_Far']:+.4f} | {r['ECE']:.4f} | {r['Brier_Score']:.4f} | "
            f"{r['Probe_Precision_pct']:.1f} / {r['Probe_Recall_pct']:.1f} / **{r['Probe_F1_pct']:.1f}** | "
            f"{r['Rollout60_Precision_pct']:.1f} / {r['Rollout60_Recall_pct']:.1f} / **{r['Rollout60_F1_pct']:.1f}** |"
        )

    lines += [
        "",
        "## Part B: House-Level Cluster Bootstrap (35 Real HM3D Houses, 10,000 Resamples) & Robustness",
        "",
        "### B1. Episode-Level vs. House-Level Cluster 95% CI",
        "",
        "| Group | Auto SR | Episode 95% CI | House-Cluster 95% CI | Auto SPL | Episode SPL CI | House-Cluster SPL CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in boot_rows:
        lines.append(
            f"| `{r['Group']}` | **{float(r['Auto_SR_pct']):.1f}%** | {r['Ep_Bootstrap_SR_CI95']} | **{r['House_Cluster_SR_CI95']}** | "
            f"{float(r['Auto_SPL_pct']):.1f}% | {r['Ep_Bootstrap_SPL_CI95']} | {r['House_Cluster_SPL_CI95']} |"
        )

    lines += [
        "",
        f"### B2. Per-House Win / Tie / Loss (35 Houses) & LOHO Robustness (`H7` LOHO Range: **`[{rob['loho_min_sr_pct']:.2f}%, {rob['loho_max_sr_pct']:.2f}%]`**)",
        "",
        "| Comparison | Houses Win / Tie / Loss | Mean House Δ SR (pp) | Paired Wilcoxon `p` |",
        "|---|---:|---:|---:|",
    ]
    for base, d in rob["house_win_tie_loss"].items():
        lines.append(
            f"| `H7` vs `{base}` | **{d['houses_win']} / {d['houses_tie']} / {d['houses_loss']}** | "
            f"{d['mean_house_sr_diff_pp']:+.2f} | **{d['wilcoxon_p']:.6f}** |"
        )

    lines += [
        "",
        "### B3. Holm-Bonferroni Multiple-Comparison Correction & Effect Size (Cohen's `h`)",
        "",
        "| Family | Benchmark | Subset | Comparison | Δ SR (pp) | Cohen's `h` | `p_raw` | `p_holm` | Sig (`<0.05`) |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in holm_rows:
        lines.append(
            f"| {r['Family']} | {r['Benchmark']} | {r['Subset']} | {r['Comparison']} | "
            f"{float(r['Delta_SR_pp']):+.1f} | {float(r['Cohens_h']):+.3f} | {float(r['p_raw']):.6f} | **{float(r['p_holm']):.6f}** | {r['Significant_Holm_005']} |"
        )

    rep_path = os.path.join(OUT_V10, "report_v10_mechanism.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved", rep_path)


if __name__ == "__main__":
    main()
