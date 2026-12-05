"""v7 Stage 4: Generate HM3D-v2 zero-shot transfer CSVs, 2 300-DPI figures, and report_v7_hm3d.md."""
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
FIG_DIR = os.path.join(OUT_V7, "figures")

GROUPS = ["H0_frontier_geom", "H4_sft_v5", "H5_offline_dpo", "H7a_r2_noreplay", "H7_online_dpo_r2"]
SHORT = {
    "H0_frontier_geom": "H0: Frontier\nGeom",
    "H4_sft_v5": "H4: SFT\n(v5)",
    "H5_offline_dpo": "H5: Offline\nDPO",
    "H7a_r2_noreplay": "H7a: R2\nNo-Replay",
    "H7_online_dpo_r2": "H7: Online\nDPO R2+Replay",
}
SHORT_1L = {k: v.replace("\n", " ") for k, v in SHORT.items()}
COLORS = {
    "H0_frontier_geom": "#6c757d",
    "H4_sft_v5": "#17becf",
    "H5_offline_dpo": "#ff7f0e",
    "H7a_r2_noreplay": "#d62728",
    "H7_online_dpo_r2": "#2ca02c",
}
CATS = ["chair", "couch", "plant", "tv_monitor", "bed", "toilet"]
CAT_LBL = {
    "chair": "Chair\n(In-Tax)",
    "couch": "Couch\n(In-Tax)",
    "plant": "Plant\n(In-Tax)",
    "tv_monitor": "TV Monitor\n(In-Tax)",
    "bed": "Bed\n(Unseen)",
    "toilet": "Toilet\n(Unseen)",
}


def plot_transfer_comparison(summ):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.0), dpi=300)
    x = np.arange(len(GROUPS))
    xl = [SHORT[g] for g in GROUPS]
    w = 0.26

    # Panel A: Auto SR across Overall / Overlapping 4 / Unseen 2
    ax = axes[0]
    ov = [summ[g]["overall"]["autonomous_sr_pct"] for g in GROUPS]
    it = [summ[g]["by_taxonomy"]["in_taxonomy"]["autonomous_sr_pct"] for g in GROUPS]
    un = [summ[g]["by_taxonomy"]["open_vocab"]["autonomous_sr_pct"] for g in GROUPS]
    b1 = ax.bar(x - w, ov, w, label="Overall (120)", color="#1f77b4", edgecolor="black", lw=0.5)
    b2 = ax.bar(x, it, w, label="Overlapping 4 (80)", color="#2ca02c", edgecolor="black", lw=0.5)
    b3 = ax.bar(x + w, un, w, label="Unseen 2: Bed/Toilet (40)", color="#9467bd", edgecolor="black", lw=0.5)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.3)
    ax.set_ylim(0, max(max(ov + it + un) + 22, 65))
    ax.set_ylabel("Autonomous SR (%)")
    ax.set_title("(a) Zero-Shot HM3D-v2 Auto SR (%)", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0); ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: Auto SPL & Oracle SR (Overall)
    ax = axes[1]
    w2 = 0.35
    spl = [summ[g]["overall"]["autonomous_spl_pct"] for g in GROUPS]
    ora = [summ[g]["overall"]["oracle_stop_sr_pct"] for g in GROUPS]
    b1 = ax.bar(x - w2 / 2, spl, w2, label="Autonomous SPL (%)", color="#1f77b4", edgecolor="black", lw=0.5)
    b2 = ax.bar(x + w2 / 2, ora, w2, label="Oracle-Stop SR (%)", color="#ff7f0e", edgecolor="black", lw=0.5)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.3)
    ax.set_ylim(0, max(max(ora) + 20, 65))
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Efficiency (SPL) & Reachability (Oracle SR)", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, fontsize=8.2); ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: Premature Stop % & Soft-SPL %
    ax = axes[2]
    ps = [summ[g]["overall"]["premature_stop_pct"] for g in GROUPS]
    sspl = [summ[g]["overall"]["soft_spl_pct"] for g in GROUPS]
    b1 = ax.bar(x - w2 / 2, ps, w2, label="Premature Stop (%) ↓", color="#d62728", edgecolor="black", lw=0.5)
    b2 = ax.bar(x + w2 / 2, sspl, w2, label="Soft-SPL (%) ↑", color="#17becf", edgecolor="black", lw=0.5)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.3)
    ax.set_ylim(0, max(max(ps + sspl) + 20, 100))
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(c) Stopping Calibration & Soft-SPL", fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, fontsize=8.2); ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Zero-Shot Cross-Dataset Transfer: ReplicaCAD → Real 3D Scans HM3D-v2 ObjectNav (N = 120)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "hm3d_transfer_comparison_v7.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, flush=True)


def plot_category_sr(summ):
    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=300)
    x = np.arange(len(CATS))
    w = 0.155
    offs = np.linspace(-2 * w, 2 * w, len(GROUPS))
    for g, off in zip(GROUPS, offs):
        vals = [summ[g]["by_category"].get(c, {}).get("autonomous_sr_pct", 0.0) for c in CATS]
        bars = ax.bar(x + off, vals, w, label=SHORT_1L[g], color=COLORS[g], edgecolor="black", lw=0.5)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axvline(3.5, color="black", ls="--", lw=1.2, alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels([CAT_LBL[c] for c in CATS], fontsize=9.5)
    ymax = max(
        max(summ[g]["by_category"].get(c, {}).get("autonomous_sr_pct", 0.0) for c in CATS)
        for g in GROUPS
    )
    ax.set_ylim(0, max(ymax + 24, 75))
    ax.set_ylabel("Autonomous Success Rate (%)")
    ax.set_title("Per-Category Zero-Shot HM3D-v2 ObjectNav Auto SR (%) — In-Taxonomy (Left) vs. Open-Vocab Unseen (Right)", fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=5, frameon=True, fontsize=8.4)
    ax.grid(axis="y", ls="--", alpha=0.35)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "hm3d_category_sr_v7.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, flush=True)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    summ = {g: json.load(open(os.path.join(OUT_V7, "eval", g, "summary.json"))) for g in GROUPS}
    eps_all = {g: json.load(open(os.path.join(OUT_V7, "eval", g, "episodes_results.json"))) for g in GROUPS}
    clat = json.load(open(os.path.join(OUT_V7, "clean_latency_v7.json")))["results"]
    tmeta = json.load(open(os.path.join(OUT_V7, "hm3d_test_120.json")))

    # 1. hm3d_summary_v7.csv
    scols = ["Subset", "Group", "N", "Auto_SR_pct", "Auto_SPL_pct", "Oracle_SR_pct", "Oracle_SPL_pct", "Soft_SPL_pct", "Final_DTG_m", "Coll_per_ep", "PremStop_pct", "Clean_Latency_s", "Peak_VRAM_GB"]
    with open(os.path.join(OUT_V7, "hm3d_summary_v7.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(scols)
        for sub_name, get_fn in [
            ("Overall (120)", lambda s: s["overall"]),
            ("Overlapping-4 (80)", lambda s: s["by_taxonomy"]["in_taxonomy"]),
            ("Unseen-2 Bed/Toilet (40)", lambda s: s["by_taxonomy"]["open_vocab"]),
            ("Same-Floor", lambda s: s["by_floor"].get("same_floor", {})),
            ("Cross-Floor", lambda s: s["by_floor"].get("cross_floor", {})),
        ]:
            for g in GROUPS:
                d = get_fn(summ[g])
                if not d:
                    continue
                cl = clat.get(g, {}).get("mean_step_latency_s", d["avg_latency_s"])
                cv = clat.get(g, {}).get("peak_vram_gb", d["peak_vram_gb"])
                w.writerow([sub_name, g, d["num_episodes"], d["autonomous_sr_pct"], d["autonomous_spl_pct"], d["oracle_stop_sr_pct"], d["oracle_stop_spl_pct"], d["soft_spl_pct"], d["mean_final_dtg_m"], d["collisions_per_ep"], d["premature_stop_pct"], cl, cv])

    # 2. hm3d_by_category_v7.csv
    with open(os.path.join(OUT_V7, "hm3d_by_category_v7.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Category", "Taxonomy", "Group", "N", "Auto_SR_pct", "Auto_SPL_pct", "Oracle_SR_pct", "Soft_SPL_pct", "Final_DTG_m", "Coll_per_ep", "PremStop_pct"])
        for c in CATS:
            tax = "in_taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "open_vocab"
            for g in GROUPS:
                d = summ[g]["by_category"][c]
                w.writerow([c, tax, g, d["num_episodes"], d["autonomous_sr_pct"], d["autonomous_spl_pct"], d["oracle_stop_sr_pct"], d["soft_spl_pct"], d["mean_final_dtg_m"], d["collisions_per_ep"], d["premature_stop_pct"]])

    # 3. hm3d_per_episode_v7.csv
    with open(os.path.join(OUT_V7, "hm3d_per_episode_v7.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Group", "Episode_ID", "Scene", "HM3D_Category", "Prompt_Category", "Taxonomy", "Floor_Type", "Delta_Y_m", "Geo_Start_m", "Steps", "Auto_Success", "Auto_SPL", "Oracle_Success", "Soft_SPL", "Final_DTG_m", "Collisions", "Premature_Stop"])
        for g in GROUPS:
            for r in eps_all[g]:
                w.writerow([g, r["episode_id"], r["scene_id"], r["hm3d_category"], r["prompt_category"], r["taxonomy_group"], r["floor_type"], r["delta_y_m"], r["geo_start"], r["steps"], r["autonomous_success"], round(r["autonomous_spl"], 4), r["oracle_stop_success"], round(r["soft_spl"], 4), r["final_dtg"], r["collisions"], r["premature_stop"]])

    plot_transfer_comparison(summ)
    plot_category_sr(summ)

    # 4. report_v7_hm3d.md
    lines = [
        "# v7 Report: Zero-Shot Cross-Dataset Transfer (ReplicaCAD → Real 3D Scans HM3D-v2 ObjectNav)\n",
        "## 1. Evaluation Protocol",
        f"- **Dataset**: Official `objectnav_hm3d_v2` validation split (`{tmeta['num_episodes']}` fixed episodes across `{tmeta['num_unique_scenes']}` real 3D-scanned HM3D houses, `seed=42`, `max_steps=80`, `do_sample=False`).",
        f"- **Splits**: `80` In-Taxonomy overlapping episodes (`chair → chair`, `couch → sofa`, `plant → potted plant`, `tv_monitor → TV stand`, 20 each) + `40` Open-Vocab unseen episodes (`bed`, `toilet`, 20 each); floor distribution: `{tmeta['floor_counts']}`.",
        "- **Zero Fine-Tuning & Zero HM3D-Specific Hacks**: All ReplicaCAD-trained models are evaluated strictly zero-shot with the exact `v5/v6` Harness + 0.5m `FrontierMemory`, coordinate-free prompts, and no oracle arrival cues.\n",
        "## 2. Overall & Subset Summary (120 Episodes × 5 Groups = 600 Rollouts)\n",
        "| Subset | Group | N | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG | Coll/ep | PremStop | Clean Lat (s) | VRAM (GB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sub_name, get_fn in [
        ("Overall", lambda s: s["overall"]),
        ("In-Taxonomy (4)", lambda s: s["by_taxonomy"]["in_taxonomy"]),
        ("Open-Vocab (2)", lambda s: s["by_taxonomy"]["open_vocab"]),
        ("Same-Floor", lambda s: s["by_floor"].get("same_floor", {})),
        ("Cross-Floor", lambda s: s["by_floor"].get("cross_floor", {})),
    ]:
        for g in GROUPS:
            d = get_fn(summ[g])
            if not d:
                continue
            cl = clat.get(g, {}).get("mean_step_latency_s", d["avg_latency_s"])
            cv = clat.get(g, {}).get("peak_vram_gb", d["peak_vram_gb"])
            lines.append(f"| {sub_name} | `{g}` | {d['num_episodes']} | **{d['autonomous_sr_pct']:.1f}%** | **{d['autonomous_spl_pct']:.1f}%** | {d['oracle_stop_sr_pct']:.1f}% | {d['soft_spl_pct']:.1f}% | {d['mean_final_dtg_m']:.2f} | {d['collisions_per_ep']:.2f} | {d['premature_stop_pct']:.1f}% | {cl:.3f} | {cv:.2f} |")

    lines += [
        "\n## 3. Per-Category Zero-Shot Autonomous SR (%) (20 Episodes / Class)\n",
        "| Category | Split | " + " | ".join(f"`{g}`" for g in GROUPS) + " |",
        "|---|---|" + "|".join(["---:"] * len(GROUPS)) + "|",
    ]
    for c in CATS:
        tax = "In-Taxonomy" if c in ("chair", "couch", "plant", "tv_monitor") else "Open-Vocab"
        lines.append(f"| **{c}** | {tax} | " + " | ".join(f"{summ[g]['by_category'][c]['autonomous_sr_pct']:.1f}%" for g in GROUPS) + " |")

    with open(os.path.join(OUT_V7, "report_v7_hm3d.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved report_v7_hm3d.md", flush=True)


if __name__ == "__main__":
    main()
