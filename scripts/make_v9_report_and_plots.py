"""v9 Head-to-Head Report, Statistical Tests & 300-DPI Plots:
Compares B1_vlmnav_7b & B2_frontier_owlv2 against v8 H4_sft_v5_250, H5_offline_dpo_250, H7_online_dpo_r2_250
on the identical 120 HM3D-v2 real 3D scan episodes (max_steps=250, 'TV' prompt alignment).
"""
import csv
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from scripts.compute_stats_v8 import bootstrap_ci, mcnemar_exact_p

OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V9 = os.path.join(ROOT, "results", "v9_external_baselines")
FIG_DIR = os.path.join(OUT_V9, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    v7_lat = json.load(open(os.path.join(OUT_V7, "clean_latency_v7.json")))["results"]
    v9_lat = json.load(open(os.path.join(OUT_V9, "clean_latency_v9.json")))

    clean_lat = {
        "B1_vlmnav_7b": (v9_lat["B1_vlmnav_7b"]["mean_step_latency_s"], v9_lat["B1_vlmnav_7b"]["peak_vram_gb"]),
        "B2_frontier_owlv2": (v9_lat["B2_frontier_owlv2"]["mean_step_latency_s"], v9_lat["B2_frontier_owlv2"]["peak_vram_gb"]),
        "H4_sft_v5_250": (v7_lat["H4_sft_v5"]["mean_step_latency_s"], v7_lat["H4_sft_v5"]["peak_vram_gb"]),
        "H5_offline_dpo_250": (v7_lat["H5_offline_dpo"]["mean_step_latency_s"], v7_lat["H5_offline_dpo"]["peak_vram_gb"]),
        "H7_online_dpo_r2_250": (v7_lat["H7_online_dpo_r2"]["mean_step_latency_s"], v7_lat["H7_online_dpo_r2"]["peak_vram_gb"]),
    }

    groups = [
        ("B1_vlmnav_7b", os.path.join(OUT_V9, "eval", "B1_vlmnav_7b")),
        ("B2_frontier_owlv2", os.path.join(OUT_V9, "eval", "B2_frontier_owlv2")),
        ("H4_sft_v5_250", os.path.join(OUT_V8, "hm3d_250", "eval", "H4_sft_v5_250")),
        ("H5_offline_dpo_250", os.path.join(OUT_V8, "hm3d_250", "eval", "H5_offline_dpo_250")),
        ("H7_online_dpo_r2_250", os.path.join(OUT_V8, "hm3d_250", "eval", "H7_online_dpo_r2_250")),
    ]
    g_names = [g for g, _ in groups]
    summaries = {g: json.load(open(os.path.join(d, "summary.json"))) for g, d in groups}
    episodes = {g: json.load(open(os.path.join(d, "episodes_results.json"))) for g, d in groups}
    ep_maps = {g: {r["episode_id"]: r for r in episodes[g]} for g in g_names}
    all_eids = sorted(ep_maps["H7_online_dpo_r2_250"].keys())

    # 1. v9_external_summary.csv (with 95% Bootstrap CI + clean latency & VRAM)
    subsets = [
        ("Overall", lambda r: True, lambda s: s["overall"]),
        ("In-Taxonomy (4)", lambda r: r["taxonomy_group"] == "in_taxonomy", lambda s: s["by_taxonomy"]["in_taxonomy"]),
        ("Open-Vocab (2)", lambda r: r["taxonomy_group"] == "open_vocab", lambda s: s["by_taxonomy"]["open_vocab"]),
        ("Same-Floor", lambda r: r["floor_type"] == "same_floor", lambda s: s["by_floor"]["same_floor"]),
        ("Cross-Floor", lambda r: r["floor_type"] == "cross_floor", lambda s: s["by_floor"]["cross_floor"]),
    ]
    sum_rows = []
    for sub_name, pred, getter in subsets:
        sub_eids = [e for e in all_eids if pred(ep_maps["H7_online_dpo_r2_250"][e])]
        for g in g_names:
            m = getter(summaries[g])
            srs = [int(ep_maps[g][e]["autonomous_success"]) for e in sub_eids]
            spls = [float(ep_maps[g][e]["autonomous_spl"]) for e in sub_eids]
            sr_m, sr_lo, sr_hi = bootstrap_ci(srs, 10000, 42, 100.0)
            spl_m, spl_lo, spl_hi = bootstrap_ci(spls, 10000, 42, 100.0)
            lat_s, vram_gb = clean_lat[g]
            sum_rows.append({
                "Subset": sub_name,
                "Group": g,
                "N": len(sub_eids),
                "Auto_SR_pct": sr_m,
                "Auto_SR_CI95": f"[{sr_lo:.1f}, {sr_hi:.1f}]",
                "Auto_SPL_pct": spl_m,
                "Auto_SPL_CI95": f"[{spl_lo:.1f}, {spl_hi:.1f}]",
                "Oracle_SR_pct": m["oracle_stop_sr_pct"],
                "Soft_SPL_pct": m["soft_spl_pct"],
                "Final_DTG_m": m["mean_final_dtg_m"],
                "Collisions_per_ep": m["collisions_per_ep"],
                "Premature_Stop_pct": m["premature_stop_pct"],
                "Steps_per_ep": m["steps_per_ep"],
                "Clean_Latency_s": lat_s,
                "Clean_FPS": round(1.0 / max(lat_s, 1e-6), 2),
                "Peak_VRAM_GB": vram_gb,
            })
    with open(os.path.join(OUT_V9, "v9_external_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 2. v9_by_category.csv
    cats = ["chair", "couch", "plant", "tv_monitor", "bed", "toilet"]
    cat_rows = []
    for c in cats:
        tax = "In-Taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "Open-Vocab"
        for g in g_names:
            m = summaries[g]["by_category"][c]
            cat_rows.append({
                "Category": c,
                "Split": tax,
                "Group": g,
                "Auto_SR_pct": m["autonomous_sr_pct"],
                "Auto_SPL_pct": m["autonomous_spl_pct"],
                "Oracle_SR_pct": m["oracle_stop_sr_pct"],
                "Final_DTG_m": m["mean_final_dtg_m"],
                "Collisions_per_ep": m["collisions_per_ep"],
                "Premature_Stop_pct": m["premature_stop_pct"],
            })
    with open(os.path.join(OUT_V9, "v9_by_category.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        w.writeheader()
        w.writerows(cat_rows)

    # 3. v9_per_episode.csv (B1 & B2 + H4/H5/H7 = 600 rows)
    ep_rows = []
    for g in g_names:
        for e in all_eids:
            r = ep_maps[g][e]
            ep_rows.append({
                "Group": g,
                "Episode_ID": r["episode_id"],
                "Scene": r["scene_id"],
                "HM3D_Category": r["hm3d_category"],
                "Prompt_Category": r["prompt_category"],
                "Taxonomy": r["taxonomy_group"],
                "Floor_Type": r["floor_type"],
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
    with open(os.path.join(OUT_V9, "v9_per_episode.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)

    # 4. v9_statistical_tests.csv (H7 vs B1_vlmnav_7b & H7 vs B2_frontier_owlv2 across subsets)
    stat_rows = []
    for sub_name, pred, _ in subsets:
        sub_eids = [e for e in all_eids if pred(ep_maps["H7_online_dpo_r2_250"][e])]
        a = [int(ep_maps["H7_online_dpo_r2_250"][e]["autonomous_success"]) for e in sub_eids]
        for gb, lbl in [
            ("B1_vlmnav_7b", "H7 (3B Ours) vs B1 (VLMnav-7B)"),
            ("B2_frontier_owlv2", "H7 (3B Ours) vs B2 (Frontier-OWLv2)"),
        ]:
            b = [int(ep_maps[gb][e]["autonomous_success"]) for e in sub_eids]
            p, n10, n01 = mcnemar_exact_p(a, b)
            stat_rows.append({
                "Subset": sub_name,
                "Comparison": lbl,
                "N": len(sub_eids),
                "H7_SR_pct": round(100.0 * sum(a) / len(a), 2),
                "Baseline_SR_pct": round(100.0 * sum(b) / len(b), 2),
                "Delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2),
                "n10_H7_only": n10,
                "n01_Base_only": n01,
                "McNemar_exact_p": round(p, 6),
                "Significant_005": p < 0.05,
            })
    with open(os.path.join(OUT_V9, "v9_statistical_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)

    # =========================================================================
    # FIGURE 1 (300 DPI): v9_external_baselines_hm3d.png
    # =========================================================================
    plt.rcParams.update({"font.size": 10.2, "axes.edgecolor": "#333333"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))

    plot_subs = ["Overall", "In-Taxonomy (4)", "Open-Vocab (2)", "Cross-Floor"]
    sub_labels = ["Overall\n(N=120)", "In-Taxonomy\n(N=80)", "Open-Vocab\n(N=40)", "Cross-Floor\n(N=25)"]
    colors = {
        "B1_vlmnav_7b": "#9467bd",
        "B2_frontier_owlv2": "#17becf",
        "H4_sft_v5_250": "#1f77b4",
        "H5_offline_dpo_250": "#ff7f0e",
        "H7_online_dpo_r2_250": "#2ca02c",
    }
    short_lbl = {
        "B1_vlmnav_7b": "B1: VLMnav-7B (Zero-Shot)",
        "B2_frontier_owlv2": "B2: Frontier + OWLv2",
        "H4_sft_v5_250": "H4: 3B SFT (v5)",
        "H5_offline_dpo_250": "H5: 3B Offline DPO",
        "H7_online_dpo_r2_250": "H7: 3B Online DPO R2+Replay (Ours)",
    }

    sr_lookup = {(r["Subset"], r["Group"]): r["Auto_SR_pct"] for r in sum_rows}
    spl_lookup = {(r["Subset"], r["Group"]): r["Auto_SPL_pct"] for r in sum_rows}

    x = np.arange(len(plot_subs))
    w = 0.16
    for i, g in enumerate(g_names):
        vals_sr = [sr_lookup[(s, g)] for s in plot_subs]
        vals_spl = [spl_lookup[(s, g)] for s in plot_subs]
        off = (i - 2) * w
        b_sr = ax1.bar(x + off, vals_sr, width=w, color=colors[g], edgecolor="#222", linewidth=0.6, label=short_lbl[g])
        b_spl = ax2.bar(x + off, vals_spl, width=w, color=colors[g], edgecolor="#222", linewidth=0.6, label=short_lbl[g])
        for b, v in zip(b_sr, vals_sr):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        for b, v in zip(b_spl, vals_spl):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax1.set_title("(a) HM3D-v2 Autonomous SR (%) by Subset", fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub_labels)
    ax1.set_ylabel("Autonomous SR (%)")
    ax1.set_ylim(0, 66)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_title("(b) HM3D-v2 Autonomous SPL (%) by Subset", fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sub_labels)
    ax2.set_ylabel("Autonomous SPL (%)")
    ax2.set_ylim(0, 30)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, fontsize=8.5, frameon=True)
    fig.suptitle("v9 External Baselines vs. On-Device 3B Online Step-DPO on HM3D-v2 Real 3D Scans (N=120, 250 steps)", fontsize=12.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    f1 = os.path.join(FIG_DIR, "v9_external_baselines_hm3d.png")
    plt.savefig(f1, dpi=300)
    plt.close()
    print("Saved", f1)

    # =========================================================================
    # FIGURE 2 (300 DPI): v9_pareto_vram_latency.png
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    markers = {
        "B1_vlmnav_7b": "D",
        "B2_frontier_owlv2": "s",
        "H4_sft_v5_250": "^",
        "H5_offline_dpo_250": "v",
        "H7_online_dpo_r2_250": "*",
    }
    sizes = {
        "B1_vlmnav_7b": 110,
        "B2_frontier_owlv2": 110,
        "H4_sft_v5_250": 110,
        "H5_offline_dpo_250": 110,
        "H7_online_dpo_r2_250": 260,
    }
    offsets_vram = {
        "B1_vlmnav_7b": (-2.4, 2.5),
        "B2_frontier_owlv2": (0.4, 2.5),
        "H4_sft_v5_250": (0.5, 2.5),
        "H5_offline_dpo_250": (0.5, -4.8),
        "H7_online_dpo_r2_250": (0.5, 2.0),
    }
    offsets_lat = {
        "B1_vlmnav_7b": (0.008, -2.5),
        "B2_frontier_owlv2": (0.008, 2.5),
        "H4_sft_v5_250": (-0.036, 3.0),
        "H5_offline_dpo_250": (0.008, -4.5),
        "H7_online_dpo_r2_250": (0.008, 1.8),
    }

    for g in g_names:
        sr = sr_lookup[("Overall", g)]
        lat_s, vram_gb = clean_lat[g]
        ax1.scatter(vram_gb, sr, s=sizes[g], marker=markers[g], color=colors[g], edgecolor="#111", linewidth=0.9, zorder=5, label=short_lbl[g])
        dx1, dy1 = offsets_vram[g]
        ax1.text(vram_gb + dx1, sr + dy1, f"{short_lbl[g].split(':')[0]}\n({vram_gb:.1f}GB, {sr:.1f}%)", fontsize=8.3, fontweight="bold", color=colors[g])

        ax2.scatter(lat_s, sr, s=sizes[g], marker=markers[g], color=colors[g], edgecolor="#111", linewidth=0.9, zorder=5, label=short_lbl[g])
        dx2, dy2 = offsets_lat[g]
        ax2.text(lat_s + dx2, sr + dy2, f"{short_lbl[g].split(':')[0]}\n({lat_s:.3f}s, {sr:.1f}%)", fontsize=8.3, fontweight="bold", color=colors[g])

    ax1.set_title("(a) Accuracy vs. Peak GPU VRAM (GB)", fontweight="bold", pad=10)
    ax1.set_xlabel("Peak GPU VRAM (GB) ↓ (Lower is better)")
    ax1.set_ylabel("HM3D-v2 Overall Auto SR (%) ↑")
    ax1.set_xlim(0, 18.5)
    ax1.set_ylim(0, 62)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_lat = max(clean_lat[g][0] for g in g_names)
    ax2.set_title("(b) Accuracy vs. Standalone Step Latency (s)", fontweight="bold", pad=10)
    ax2.set_xlabel("Standalone Step Latency (s/step) ↓ (Lower is faster)")
    ax2.set_ylabel("HM3D-v2 Overall Auto SR (%) ↑")
    ax2.set_xlim(0, max(0.28, max_lat + 0.06))
    ax2.set_ylim(0, 62)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, fontsize=8.3, frameon=True)
    fig.suptitle("v9 On-Device Efficiency Pareto Frontier on HM3D-v2 Real 3D Scans (Standalone RTX 4090)", fontsize=12.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    f2 = os.path.join(FIG_DIR, "v9_pareto_vram_latency.png")
    plt.savefig(f2, dpi=300)
    plt.close()
    print("Saved", f2)

    # =========================================================================
    # MARKDOWN REPORT: report_v9.md
    # =========================================================================
    lines = [
        "# v9 Report: External Open-Source Baselines Head-to-Head on HM3D-v2 Real 3D Scans (N=120, max_steps=250)",
        "",
        "## 1. Fair Evaluation Protocol",
        "- **Identical Benchmark**: Official `objectnav_hm3d_v2` validation split (`120` fixed episodes across `35` real HM3D houses; `80` In-Taxonomy 4 classes + `40` Open-Vocab `bed`/`toilet`; `95` same-floor + `25` cross-floor).",
        "- **Identical Constraints**: `max_steps=250`, `'TV'` prompt alignment, `1.15m / -15°` RGB-D camera, 6-action space, zero goal coordinates, zero arrival cues, strict official Habitat viewpoint criterion (`DTG <= 0.35m`), deterministic greedy decoding.",
        "- **External Baselines**:",
        "  1. `B1_vlmnav_7b`: Zero-shot **VLMnav** visual-action-marker paradigm on `Qwen2.5-VL-7B-Instruct` (~15.6 GB VRAM).",
        "  2. `B2_frontier_owlv2`: Modular **CoW/FBE-Detector** paradigm (`FrontierMemory` + `google/owlv2-base-patch16-ensemble` open-vocab detector, fixed `score >= 0.25`, depth-median `<= 1.2m` stop & bearing-guided approach).",
        "",
        "## 2. 5-Group Head-to-Head Summary (Overall & Subsets)",
        "",
        "| Subset | Group | N | Auto SR [95% CI] | Auto SPL [95% CI] | Oracle SR | Final DTG (m) | Coll/ep | PremStop | Clean Lat (s) | FPS | VRAM (GB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sum_rows:
        lines.append(
            f"| {r['Subset']} | `{r['Group']}` | {r['N']} | **{r['Auto_SR_pct']:.1f}%** {r['Auto_SR_CI95']} | "
            f"{r['Auto_SPL_pct']:.1f}% {r['Auto_SPL_CI95']} | {r['Oracle_SR_pct']:.1f}% | {r['Final_DTG_m']:.2f} | "
            f"{r['Collisions_per_ep']:.2f} | {r['Premature_Stop_pct']:.1f}% | {r['Clean_Latency_s']:.4f} | {r['Clean_FPS']:.1f} | {r['Peak_VRAM_GB']:.2f} |"
        )

    lines += [
        "",
        "## 3. Per-Category Auto SR (%) (20 Episodes / Class)",
        "",
        "| Category | Split | `B1` VLMnav-7B | `B2` Frontier-OWLv2 | `H4` SFT | `H5` Offline DPO | **`H7` Online R2+Replay (Ours)** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in cats:
        tax = "In-Taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "Open-Vocab"
        vals = [summaries[g]["by_category"][c]["autonomous_sr_pct"] for g in g_names]
        lines.append(f"| **{c}** | {tax} | {vals[0]:.1f}% | {vals[1]:.1f}% | {vals[2]:.1f}% | {vals[3]:.1f}% | **{vals[4]:.1f}%** |")

    lines += [
        "",
        "## 4. Exact Two-Sided McNemar Significance Tests (`H7` vs. External Baselines)",
        "",
        "| Subset | Comparison | N | H7 SR (%) | Baseline SR (%) | Δ (pp) | Discordant (`n10/n01`) | McNemar Exact `p` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stat_rows:
        lines.append(
            f"| {r['Subset']} | {r['Comparison']} | {r['N']} | {r['H7_SR_pct']:.1f}% | {r['Baseline_SR_pct']:.1f}% | "
            f"{r['Delta_pp']:+.1f} | {r['n10_H7_only']}/{r['n01_Base_only']} | **{r['McNemar_exact_p']:.6f}** |"
        )

    rep_path = os.path.join(OUT_V9, "report_v9.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved", rep_path)


if __name__ == "__main__":
    main()
