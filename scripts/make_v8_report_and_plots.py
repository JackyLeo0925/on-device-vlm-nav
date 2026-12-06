"""v8 Report & 300-DPI Figure Generator: Part A (HM3D-v2 250-step + 'TV'), Part B (Component Ablation), Part C (3-Seed Mean +- Std)."""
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
OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
FIG_DIR = os.path.join(OUT_V8, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def compute_horizon_curve(results, horizons=(80, 150, 250)):
    """Exact Auto SR & Oracle SR at each step budget K from deterministic 250-step rollouts."""
    n = max(len(results), 1)
    out = {}
    for k in horizons:
        auto_ok = sum(1 for r in results if int(r["autonomous_success"]) == 1 and int(r["steps"]) <= k)
        ora_ok = sum(1 for r in results if r.get("first_reach_step") is not None and int(r["first_reach_step"]) <= k)
        out[k] = {
            "auto_sr_pct": round(100.0 * auto_ok / n, 2),
            "oracle_sr_pct": round(100.0 * ora_ok / n, 2),
        }
    return out


def main():
    # =========================================================================
    # PART A: HM3D-v2 max_steps=250 + 'TV' prompt alignment
    # =========================================================================
    hm3d_groups = ["H4_sft_v5_250", "H5_offline_dpo_250", "H7_online_dpo_r2_250"]
    hm3d_summaries = {}
    hm3d_episodes = {}
    for g in hm3d_groups:
        sdir = os.path.join(OUT_V8, "hm3d_250", "eval", g)
        hm3d_summaries[g] = json.load(open(os.path.join(sdir, "summary.json")))
        hm3d_episodes[g] = json.load(open(os.path.join(sdir, "episodes_results.json")))

    # Also load v7 80-step summaries for direct comparison
    v7_map = {
        "H4_sft_v5_250": json.load(open(os.path.join(OUT_V7, "eval", "H4_sft_v5", "summary.json"))),
        "H5_offline_dpo_250": json.load(open(os.path.join(OUT_V7, "eval", "H5_offline_dpo", "summary.json"))),
        "H7_online_dpo_r2_250": json.load(open(os.path.join(OUT_V7, "eval", "H7_online_dpo_r2", "summary.json"))),
    }

    # 1. hm3d_v8_250_summary.csv
    sum_rows = []
    subsets = [
        ("Overall", lambda s: s["overall"]),
        ("In-Taxonomy (4)", lambda s: s["by_taxonomy"]["in_taxonomy"]),
        ("Open-Vocab (2)", lambda s: s["by_taxonomy"]["open_vocab"]),
        ("Same-Floor", lambda s: s["by_floor"]["same_floor"]),
        ("Cross-Floor", lambda s: s["by_floor"]["cross_floor"]),
    ]
    for sub_name, getter in subsets:
        for g in hm3d_groups:
            m = getter(hm3d_summaries[g])
            sum_rows.append({
                "Subset": sub_name,
                "Group": g,
                "N": m["num_episodes"],
                "Auto_SR_pct": m["autonomous_sr_pct"],
                "Auto_SPL_pct": m["autonomous_spl_pct"],
                "Oracle_SR_pct": m["oracle_stop_sr_pct"],
                "Soft_SPL_pct": m["soft_spl_pct"],
                "Final_DTG_m": m["mean_final_dtg_m"],
                "Collisions_per_ep": m["collisions_per_ep"],
                "Premature_Stop_pct": m["premature_stop_pct"],
                "Steps_per_ep": m["steps_per_ep"],
                "Peak_VRAM_GB": m["peak_vram_gb"],
            })
    with open(os.path.join(OUT_V8, "hm3d_v8_250_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 2. hm3d_v8_250_by_category.csv
    cats = ["chair", "couch", "plant", "tv_monitor", "bed", "toilet"]
    cat_rows = []
    for c in cats:
        tax = "In-Taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "Open-Vocab"
        for g in hm3d_groups:
            m = hm3d_summaries[g]["by_category"][c]
            m7 = v7_map[g]["by_category"][c]
            cat_rows.append({
                "Category": c,
                "Split": tax,
                "Group": g,
                "v7_80_Auto_SR_pct": m7["autonomous_sr_pct"],
                "v8_250_Auto_SR_pct": m["autonomous_sr_pct"],
                "Delta_Auto_SR_pp": round(m["autonomous_sr_pct"] - m7["autonomous_sr_pct"], 2),
                "v8_250_Auto_SPL_pct": m["autonomous_spl_pct"],
                "v8_250_Oracle_SR_pct": m["oracle_stop_sr_pct"],
                "v8_250_Final_DTG_m": m["mean_final_dtg_m"],
                "v8_250_PremStop_pct": m["premature_stop_pct"],
            })
    with open(os.path.join(OUT_V8, "hm3d_v8_250_by_category.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        w.writeheader()
        w.writerows(cat_rows)

    # 3. hm3d_v8_250_per_episode.csv
    ep_rows = []
    for g in hm3d_groups:
        for r in hm3d_episodes[g]:
            ep_rows.append({
                "Group": g,
                "Episode_ID": r["episode_id"],
                "Scene": r["scene_id"],
                "HM3D_Category": r["hm3d_category"],
                "Prompt_Category": r["prompt_category"],
                "Taxonomy": r["taxonomy_group"],
                "Floor_Type": r["floor_type"],
                "Delta_Y_m": r["delta_y_m"],
                "Geo_Start_m": r["geo_start"],
                "Steps": r["steps"],
                "First_Reach_Step": r.get("first_reach_step", ""),
                "Auto_Success": r["autonomous_success"],
                "Auto_SPL": r["autonomous_spl"],
                "Oracle_Success": r["oracle_stop_success"],
                "Soft_SPL": r["soft_spl"],
                "Final_DTG_m": r["final_dtg"],
                "Collisions": r["collisions"],
                "Premature_Stop": r["premature_stop"],
            })
    with open(os.path.join(OUT_V8, "hm3d_v8_250_per_episode.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)

    # Horizon curves (80 / 150 / 250)
    horizons = [80, 150, 250]
    horizon_curves = {g: compute_horizon_curve(hm3d_episodes[g], horizons) for g in hm3d_groups}

    # =========================================================================
    # PART B: Component Ablation (ReplicaCAD 60 unseen episodes)
    # =========================================================================
    o7_full = json.load(open(os.path.join(OUT_V6, "eval", "O7_online_dpo_r2", "summary.json")))["overall"]
    o7a_norep = json.load(open(os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "summary.json")))["overall"]
    a1_nonll = json.load(open(os.path.join(OUT_V8, "rcad_eval", "A1_no_nll_anchor", "summary.json")))["overall"]
    a2_unif = json.load(open(os.path.join(OUT_V8, "rcad_eval", "A2_uniform_weights", "summary.json")))["overall"]

    abl_entries = [
        ("O7_online_dpo_r2 (Full Ours)", "Replay + NLL Anchor (0.1) + Failure Weights", o7_full),
        ("A2_uniform_weights (w/o Weighting)", "Replay + NLL Anchor (0.1), Uniform w=1.0", a2_unif),
        ("A1_no_nll_anchor (w/o NLL Anchor)", "Replay + Failure Weights, nll_coef=0.0", a1_nonll),
        ("O7a_r2_noreplay (w/o Replay)", "NLL Anchor (0.1) + Failure Weights, No R1 Replay", o7a_norep),
    ]
    abl_rows = []
    for name, desc, m in abl_entries:
        abl_rows.append({
            "Variant": name,
            "Configuration": desc,
            "Auto_SR_pct": m["autonomous_sr_pct"],
            "Delta_vs_Full_pp": round(m["autonomous_sr_pct"] - o7_full["autonomous_sr_pct"], 2),
            "Auto_SPL_pct": m["autonomous_spl_pct"],
            "Oracle_SR_pct": m["oracle_stop_sr_pct"],
            "Soft_SPL_pct": m["soft_spl_pct"],
            "Final_DTG_m": m["mean_final_dtg_m"],
            "Collisions_per_ep": m["collisions_per_ep"],
            "Premature_Stop_pct": m["premature_stop_pct"],
        })
    with open(os.path.join(OUT_V8, "v8_component_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl_rows[0].keys()))
        w.writeheader()
        w.writerows(abl_rows)

    # =========================================================================
    # PART C: 3-Seed Reproducibility (seed=42, 123, 2026)
    # =========================================================================
    s123 = json.load(open(os.path.join(OUT_V8, "rcad_eval", "O7_seed123", "summary.json")))["overall"]
    s2026 = json.load(open(os.path.join(OUT_V8, "rcad_eval", "O7_seed2026", "summary.json")))["overall"]
    seed_entries = [
        ("O7_seed42", 42, o7_full),
        ("O7_seed123", 123, s123),
        ("O7_seed2026", 2026, s2026),
    ]
    metric_keys = [
        ("Auto_SR_pct", "autonomous_sr_pct"),
        ("Auto_SPL_pct", "autonomous_spl_pct"),
        ("Oracle_SR_pct", "oracle_stop_sr_pct"),
        ("Soft_SPL_pct", "soft_spl_pct"),
        ("Final_DTG_m", "mean_final_dtg_m"),
        ("Collisions_per_ep", "collisions_per_ep"),
        ("Premature_Stop_pct", "premature_stop_pct"),
    ]
    ms_rows = []
    for name, sd, m in seed_entries:
        row = {"Run": name, "Seed": sd}
        for col, k in metric_keys:
            row[col] = m[k]
        ms_rows.append(row)

    mean_row = {"Run": "Mean", "Seed": "-"}
    std_row = {"Run": "Std (ddof=1)", "Seed": "-"}
    ms_stats = {}
    for col, k in metric_keys:
        vals = np.array([m[k] for _, _, m in seed_entries], dtype=float)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        mean_row[col] = round(mu, 2)
        std_row[col] = round(sd, 2)
        ms_stats[col] = (mu, sd)
    ms_rows.append(mean_row)
    ms_rows.append(std_row)

    with open(os.path.join(OUT_V8, "v8_multiseed_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ms_rows[0].keys()))
        w.writeheader()
        w.writerows(ms_rows)

    # =========================================================================
    # FIGURE 1 (300 DPI): v8_hm3d_horizon_and_tv_fix.png
    # =========================================================================
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#333333"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    colors_g = {
        "H4_sft_v5_250": "#1f77b4",
        "H5_offline_dpo_250": "#ff7f0e",
        "H7_online_dpo_r2_250": "#2ca02c",
    }
    labels_g = {
        "H4_sft_v5_250": "H4: SFT (v5)",
        "H5_offline_dpo_250": "H5: Offline DPO",
        "H7_online_dpo_r2_250": "H7: Online DPO R2+Replay (Ours)",
    }

    xs = np.array(horizons)
    for g in hm3d_groups:
        ys_auto = [horizon_curves[g][k]["auto_sr_pct"] for k in horizons]
        ys_ora = [horizon_curves[g][k]["oracle_sr_pct"] for k in horizons]
        ax1.plot(xs, ys_auto, marker="o", linewidth=2.5, markersize=7, color=colors_g[g], label=f"{labels_g[g]} (Auto SR)")
        ax1.plot(xs, ys_ora, marker="s", linewidth=1.6, markersize=5.5, linestyle="--", alpha=0.65, color=colors_g[g], label=f"{labels_g[g]} (Oracle SR)")
        for x, ya in zip(xs, ys_auto):
            dy = 2.0 if g == "H7_online_dpo_r2_250" else (-4.2 if g == "H5_offline_dpo_250" else 1.8)
            ax1.text(x, ya + dy, f"{ya:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=colors_g[g])

    ax1.set_title("(a) HM3D-v2 Zero-Shot SR vs. Step Budget (80 → 250)", fontweight="bold", pad=10)
    ax1.set_xlabel("Max Steps per Episode (with 'TV' Prompt Alignment)")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_xticks(horizons)
    ax1.set_xlim(60, 272)
    ax1.set_ylim(0, 82)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=1)

    # Panel (b): 6-category Auto SR at 250 steps (+ dashed outline of v7 80-step H7 for TV gain!)
    cat_labels = ["Chair\n(In-Tax)", "Couch\n(In-Tax)", "Plant\n(In-Tax)", "TV Monitor\n('TV' Fix)", "Bed\n(Unseen)", "Toilet\n(Unseen)"]
    x2 = np.arange(len(cats))
    w = 0.25
    for idx_g, g in enumerate(hm3d_groups):
        vals = [hm3d_summaries[g]["by_category"][c]["autonomous_sr_pct"] for c in cats]
        bars = ax2.bar(x2 + (idx_g - 1) * w, vals, width=w, color=colors_g[g], edgecolor="#222222", linewidth=0.7, label=labels_g[g])
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.axvline(3.5, color="#666666", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.set_title("(b) Per-Category HM3D-v2 Auto SR (%) at max_steps=250", fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cat_labels)
    ax2.set_ylabel("Autonomous SR (%)")
    ax2.set_ylim(0, 95)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("v8 Part A: HM3D-v2 Long-Horizon Transfer (max_steps=250) & Natural 'TV' Prompt Alignment (N=120)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f1 = os.path.join(FIG_DIR, "v8_hm3d_horizon_and_tv_fix.png")
    plt.savefig(f1, dpi=300)
    plt.close()
    print(f"Saved {f1}")

    # =========================================================================
    # FIGURE 2 (300 DPI): v8_ablation_and_multiseed.png
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    abl_labels = ["Full Ours\n(O7 R2+Replay)", "w/o Failure\nWeighting (A2)", "w/o NLL\nAnchor (A1)", "w/o Cumul.\nReplay (O7a)"]
    x_a = np.arange(len(abl_labels))
    w_a = 0.25
    sr_a = [m["autonomous_sr_pct"] for _, _, m in abl_entries]
    spl_a = [m["autonomous_spl_pct"] for _, _, m in abl_entries]
    prem_a = [m["premature_stop_pct"] for _, _, m in abl_entries]

    b1 = ax1.bar(x_a - w_a, sr_a, width=w_a, color="#2ca02c", edgecolor="#222", linewidth=0.7, label="Auto SR (%) ↑")
    b2 = ax1.bar(x_a, spl_a, width=w_a, color="#1f77b4", edgecolor="#222", linewidth=0.7, label="Auto SPL (%) ↑")
    b3 = ax1.bar(x_a + w_a, prem_a, width=w_a, color="#d62728", edgecolor="#222", linewidth=0.7, label="Premature Stop (%) ↓")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_title("(a) Loss & Replay Component Ablation (ReplicaCAD, N=60)", fontweight="bold", pad=10)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(abl_labels)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 98)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", fontsize=8.3, frameon=True, ncol=3)

    # Panel (b): 3-seed Mean +- Std bar chart with individual seed dots
    ms_metrics = [
        ("Auto SR", "Auto_SR_pct", "#2ca02c"),
        ("Auto SPL", "Auto_SPL_pct", "#1f77b4"),
        ("Oracle SR", "Oracle_SR_pct", "#ff7f0e"),
        ("Soft-SPL", "Soft_SPL_pct", "#17becf"),
        ("PremStop ↓", "Premature_Stop_pct", "#d62728"),
    ]
    x_m = np.arange(len(ms_metrics))
    means = [ms_stats[col][0] for _, col, _ in ms_metrics]
    stds = [ms_stats[col][1] for _, col, _ in ms_metrics]
    cols_m = [c for _, _, c in ms_metrics]
    bars_m = ax2.bar(x_m, means, yerr=stds, capsize=5, width=0.55, color=cols_m, alpha=0.85, edgecolor="#222", linewidth=0.8, error_kw={"elinewidth": 1.6, "ecolor": "#111"})
    for i, (_, col, _) in enumerate(ms_metrics):
        pts = [r[col] for r in ms_rows[:3]]
        ax2.scatter([i - 0.1, i, i + 0.1], pts, color="#111111", s=24, zorder=5, label="Individual Seeds (42/123/2026)" if i == 0 else None)
        ax2.text(i, means[i] + stds[i] + 2.2, f"{means[i]:.1f}±{stds[i]:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_title("(b) 3-Seed Reproducibility (seed=42, 123, 2026)", fontweight="bold", pad=10)
    ax2.set_xticks(x_m)
    ax2.set_xticklabels([lbl for lbl, _, _ in ms_metrics])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 96)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.suptitle("v8 Parts B & C: Mechanism Ablation & Multi-Seed Reproducibility on Unseen ReplicaCAD ObjectNav", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = os.path.join(FIG_DIR, "v8_ablation_and_multiseed.png")
    plt.savefig(f2, dpi=300)
    plt.close()
    print(f"Saved {f2}")

    # =========================================================================
    # MARKDOWN REPORT: report_v8.md
    # =========================================================================
    lines = [
        "# v8 Report: Reviewer-Grade Strengthening (HM3D-v2 250-Step + 'TV' Alignment, Loss Ablations & 3-Seed Reproducibility)",
        "",
        "## Part A: HM3D-v2 Real 3D Scans (`max_steps=250` + `'TV'` Prompt Alignment, N=120)",
        "",
        "### A1. Subset Summary (Overall / In-Taxonomy / Open-Vocab / Same-Floor / Cross-Floor)",
        "",
        "| Subset | Group | N | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop | Steps/ep |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sum_rows:
        lines.append(
            f"| {r['Subset']} | `{r['Group']}` | {r['N']} | **{r['Auto_SR_pct']:.1f}%** | **{r['Auto_SPL_pct']:.1f}%** | "
            f"{r['Oracle_SR_pct']:.1f}% | {r['Soft_SPL_pct']:.1f}% | {r['Final_DTG_m']:.2f} | {r['Collisions_per_ep']:.2f} | "
            f"{r['Premature_Stop_pct']:.1f}% | {r['Steps_per_ep']:.1f} |"
        )

    lines += [
        "",
        "### A2. Step-Budget Scaling Curve (`max_steps = 80 → 150 → 250`, with `'TV'` Alignment)",
        "",
        "| Group | Auto SR @80 | Auto SR @150 | Auto SR @250 | Oracle SR @80 | Oracle SR @150 | Oracle SR @250 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in hm3d_groups:
        hc = horizon_curves[g]
        lines.append(
            f"| `{g}` | {hc[80]['auto_sr_pct']:.1f}% | {hc[150]['auto_sr_pct']:.1f}% | **{hc[250]['auto_sr_pct']:.1f}%** | "
            f"{hc[80]['oracle_sr_pct']:.1f}% | {hc[150]['oracle_sr_pct']:.1f}% | **{hc[250]['oracle_sr_pct']:.1f}%** |"
        )

    lines += [
        "",
        "### A3. Per-Category Auto SR (%) — v7 (80 steps, `'TV stand'`) vs. v8 (250 steps, `'TV'`)",
        "",
        "| Category | Split | `H4` v7→v8 | `H5` v7→v8 | **`H7` v7→v8 (Oracle@250)** |",
        "|---|---|---:|---:|---:|",
    ]
    for c in cats:
        tax = "In-Taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "Open-Vocab"
        h4_7, h4_8 = v7_map["H4_sft_v5_250"]["by_category"][c]["autonomous_sr_pct"], hm3d_summaries["H4_sft_v5_250"]["by_category"][c]["autonomous_sr_pct"]
        h5_7, h5_8 = v7_map["H5_offline_dpo_250"]["by_category"][c]["autonomous_sr_pct"], hm3d_summaries["H5_offline_dpo_250"]["by_category"][c]["autonomous_sr_pct"]
        h7_7, h7_8 = v7_map["H7_online_dpo_r2_250"]["by_category"][c]["autonomous_sr_pct"], hm3d_summaries["H7_online_dpo_r2_250"]["by_category"][c]["autonomous_sr_pct"]
        h7_ora = hm3d_summaries["H7_online_dpo_r2_250"]["by_category"][c]["oracle_stop_sr_pct"]
        lines.append(f"| **{c}** | {tax} | {h4_7:.1f}% → {h4_8:.1f}% | {h5_7:.1f}% → {h5_8:.1f}% | **{h7_7:.1f}% → {h7_8:.1f}%** ({h7_ora:.1f}%) |")

    lines += [
        "",
        "## Part B: Loss & Replay Component Ablation (ReplicaCAD, N=60)",
        "",
        "| Variant | Configuration | Auto SR | Δ vs Full | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in abl_rows:
        lines.append(
            f"| `{r['Variant']}` | {r['Configuration']} | **{r['Auto_SR_pct']:.2f}%** | {r['Delta_vs_Full_pp']:+.2f} pp | "
            f"{r['Auto_SPL_pct']:.2f}% | {r['Oracle_SR_pct']:.2f}% | {r['Soft_SPL_pct']:.2f}% | {r['Final_DTG_m']:.2f} | "
            f"{r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Part C: 3-Seed Reproducibility (`seed = 42, 123, 2026`, ReplicaCAD, N=60)",
        "",
        "| Run | Seed | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | PremStop (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ms_rows:
        lines.append(
            f"| `{r['Run']}` | {r['Seed']} | {r['Auto_SR_pct']:.2f} | {r['Auto_SPL_pct']:.2f} | {r['Oracle_SR_pct']:.2f} | "
            f"{r['Soft_SPL_pct']:.2f} | {r['Final_DTG_m']:.2f} | {r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.2f} |"
        )

    rep_path = os.path.join(OUT_V8, "report_v8.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {rep_path}")


if __name__ == "__main__":
    main()
