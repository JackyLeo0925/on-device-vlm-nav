"""Generate v6 Online Step-DPO CSV tables, 2 300-DPI figures, and report_v6_online_dpo.md."""
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
FIG_DIR = os.path.join(OUT_V6, "figures")

GROUPS = ["O4_sft_v5", "O5_offline_dpo", "O6_online_dpo_r1", "O7_online_dpo_r2"]
SHORT = {
    "O4_sft_v5": "O4: SFT\n(v5 Baseline)",
    "O5_offline_dpo": "O5: Offline\nDPO (Control)",
    "O6_online_dpo_r1": "O6: Online\nStep-DPO R1",
    "O7_online_dpo_r2": "O7: Online\nStep-DPO R2",
}
SHORT_1L = {k: v.replace("\n", " ") for k, v in SHORT.items()}
COLORS = {
    "O4_sft_v5": "#7f7f7f",
    "O5_offline_dpo": "#ff7f0e",
    "O6_online_dpo_r1": "#1f77b4",
    "O7_online_dpo_r2": "#2ca02c",
}
CATS = ["sofa", "chair", "table", "tv_stand", "potted_plant", "refrigerator"]
CAT_LBL = {"sofa": "Sofa", "chair": "Chair", "table": "Table", "tv_stand": "TV Stand", "potted_plant": "Potted Plant", "refrigerator": "Refrigerator"}


def load_all():
    summ = {"O4_sft_v5": json.load(open(os.path.join(OUT_V5, "eval", "O4_3B_harness_lora", "summary.json")))}
    eps = {"O4_sft_v5": json.load(open(os.path.join(OUT_V5, "eval", "O4_3B_harness_lora", "episodes_results.json")))}
    for g in GROUPS[1:]:
        summ[g] = json.load(open(os.path.join(OUT_V6, "eval", g, "summary.json")))
        eps[g] = json.load(open(os.path.join(OUT_V6, "eval", g, "episodes_results.json")))
    norep_p = os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "summary.json")
    norep = json.load(open(norep_p)) if os.path.exists(norep_p) else None
    return summ, eps, norep


def plot_progression(summ):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), dpi=300)
    x = np.arange(len(GROUPS))
    xl = [SHORT[g] for g in GROUPS]

    # Panel A: Auto SR & Premature Stop trend
    ax = axes[0]
    sr = [summ[g]["overall"]["autonomous_sr_pct"] for g in GROUPS]
    ps = [summ[g]["overall"]["premature_stop_pct"] for g in GROUPS]
    ax.plot(x, sr, marker="o", lw=2.6, markersize=8, color="#2ca02c", label="Autonomous SR (%) ↑")
    ax.plot(x, ps, marker="s", lw=2.4, ls="--", markersize=7.5, color="#d62728", label="Premature Stop (%) ↓")
    for i, (v1, v2) in enumerate(zip(sr, ps)):
        y1_off = 9 if v1 >= v2 else -15
        y2_off = -15 if v1 >= v2 else 9
        ax.annotate(f"{v1:.1f}%", (x[i], v1), textcoords="offset points", xytext=(0, y1_off), ha="center", fontsize=8.8, fontweight="bold", color="#1b7837")
        ax.annotate(f"{v2:.1f}%", (x[i], v2), textcoords="offset points", xytext=(0, y2_off), ha="center", fontsize=8.8, fontweight="bold", color="#b2182b")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.8)
    ax.set_ylim(-4, 82); ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Auto SR ↑ vs. Premature Stop ↓", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True); ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: Auto SPL & Oracle SR bars
    ax = axes[1]
    w = 0.35
    spl = [summ[g]["overall"]["autonomous_spl_pct"] for g in GROUPS]
    ora = [summ[g]["overall"]["oracle_stop_sr_pct"] for g in GROUPS]
    b1 = ax.bar(x - w / 2, spl, w, label="Autonomous SPL (%)", color="#1f77b4", edgecolor="black", lw=0.6)
    b2 = ax.bar(x + w / 2, ora, w, label="Oracle-Stop SR (%)", color="#9467bd", edgecolor="black", lw=0.6)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.8)
    ax.set_ylim(0, max(ora) + 18); ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Path Efficiency (SPL) & Reachability", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True); ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: Soft-SPL & Mean Final DTG
    ax = axes[2]
    sspl = [summ[g]["overall"]["soft_spl_pct"] for g in GROUPS]
    b = ax.bar(x, sspl, 0.48, color=[COLORS[g] for g in GROUPS], edgecolor="black", lw=0.6)
    for bar, g in zip(b, GROUPS):
        h = bar.get_height()
        dtg = summ[g]["overall"]["mean_final_dtg_m"]
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%\n({dtg:.2f}m)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.8)
    ax.set_ylim(0, max(sspl) + 18); ax.set_ylabel("Soft-SPL (%)")
    ax.set_title("(c) Soft-SPL (%) & Final DTG (m)", fontweight="bold", pad=10)
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("v6 Failure-Targeted Iterative Online Step-DPO on Unseen ReplicaCAD ObjectNav (N = 60)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "v6_iterative_progression.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, flush=True)


def plot_category_gain(summ):
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=300)
    x = np.arange(len(CATS))
    w = 0.19
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for g, off in zip(GROUPS, offs):
        vals = [summ[g]["by_category"][c]["autonomous_sr_pct"] for c in CATS]
        bars = ax.bar(x + off, vals, w, label=SHORT_1L[g], color=COLORS[g], edgecolor="black", lw=0.6)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([CAT_LBL[c] for c in CATS], fontsize=10)
    ax.set_ylim(0, 114); ax.set_ylabel("Autonomous Success Rate (%)")
    ax.set_title("Per-Category ObjectNav Autonomous SR (%): SFT vs. Offline DPO vs. Iterative Online Step-DPO (10 Eps / Class)", fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=8.8)
    ax.grid(axis="y", ls="--", alpha=0.35)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "v6_category_gain.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("Saved", out, flush=True)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    summ, eps, norep = load_all()
    mstats = json.load(open(os.path.join(OUT_V6, "online_mining_stats.json")))

    with open(os.path.join(OUT_V6, "v6_summary_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Group", "N", "Auto_SR_pct", "Auto_SPL_pct", "Oracle_SR_pct", "Oracle_SPL_pct", "Soft_SPL_pct", "Final_DTG_m", "Collisions_per_ep", "Premature_Stop_pct", "Avg_Latency_s", "Peak_VRAM_GB"])
        for g in GROUPS:
            s = summ[g]["overall"]
            w.writerow([g, s["num_episodes"], s["autonomous_sr_pct"], s["autonomous_spl_pct"], s["oracle_stop_sr_pct"], s["oracle_stop_spl_pct"], s["soft_spl_pct"], s["mean_final_dtg_m"], s["collisions_per_ep"], s["premature_stop_pct"], s["avg_latency_s"], s["peak_vram_gb"]])

    with open(os.path.join(OUT_V6, "v6_by_category.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Category", "Group", "N", "Auto_SR_pct", "Auto_SPL_pct", "Oracle_SR_pct", "Soft_SPL_pct", "Final_DTG_m", "Collisions_per_ep", "Premature_Stop_pct"])
        for c in CATS:
            for g in GROUPS:
                s = summ[g]["by_category"][c]
                w.writerow([c, g, s["num_episodes"], s["autonomous_sr_pct"], s["autonomous_spl_pct"], s["oracle_stop_sr_pct"], s["soft_spl_pct"], s["mean_final_dtg_m"], s["collisions_per_ep"], s["premature_stop_pct"]])

    with open(os.path.join(OUT_V6, "v6_per_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Group", "Episode_ID", "Scene_ID", "Category", "Geo_Start_m", "Steps", "Auto_Success", "Auto_SPL", "Oracle_Success", "Soft_SPL", "Final_DTG_m", "Collisions", "Premature_Stop"])
        for g in GROUPS:
            for r in eps[g]:
                w.writerow([g, r["episode_id"], r["scene_id"], r["target_category"], r["geo_start"], r["steps"], r["autonomous_success"], round(r["autonomous_spl"], 4), r["oracle_stop_success"], round(r["soft_spl"], 4), r["final_dtg"], r["collisions"], r["premature_stop"]])

    plot_progression(summ)
    plot_category_gain(summ)

    r1t, r1v = mstats["round_1"]["train"], mstats["round_1"]["val"]
    r2t, r2v = mstats["round_2"]["train"], mstats["round_2"]["val"]
    lines = [
        "# v6 Report: Failure-Targeted Iterative Online Step-DPO for Coordinate-Free ObjectNav\n",
        "## 1. Closed-Loop Online Failure Mining Statistics (`online_mining_stats.json`)",
        f"- **Round 1 (from `O4_sft_v5`, 180 Train / 30 Val rollouts)**:",
        f"  - Train closed-loop SR `{r1t['rollout_auto_sr_pct']}%`, Premature Stop `{r1t['rollout_premature_stop_pct']}%` → **`{r1t['total_pairs']}` pairs**: `FP_STOP={r1t['counts_by_type']['FP_STOP']}` (`{r1t['pct_by_type']['FP_STOP']}%`), `FN_STOP={r1t['counts_by_type']['FN_STOP']}` (`{r1t['pct_by_type']['FN_STOP']}%`), `COLL_DETOUR={r1t['counts_by_type']['COLL_DETOUR']}` (`{r1t['pct_by_type']['COLL_DETOUR']}%`).",
        f"  - Val (`{r1v['total_pairs']}` pairs): `FP_STOP={r1v['counts_by_type']['FP_STOP']}`, `FN_STOP={r1v['counts_by_type']['FN_STOP']}`, `COLL_DETOUR={r1v['counts_by_type']['COLL_DETOUR']}`.",
        f"- **Round 2 (from `O6_online_dpo_r1`, 180 Train / 30 Val rollouts)**:",
        f"  - Train closed-loop SR rose to **`{r2t['rollout_auto_sr_pct']}%`**, Premature Stop dropped to **`{r2t['rollout_premature_stop_pct']}%`** → **`{r2t['total_pairs']}` fresh pairs**: `FP_STOP={r2t['counts_by_type']['FP_STOP']}` (`{r2t['pct_by_type']['FP_STOP']}%`), `FN_STOP={r2t['counts_by_type']['FN_STOP']}` (`{r2t['pct_by_type']['FN_STOP']}%`), `COLL_DETOUR={r2t['counts_by_type']['COLL_DETOUR']}` (`{r2t['pct_by_type']['COLL_DETOUR']}%`).",
        f"  - Val closed-loop SR rose from `26.67%` to **`{r2v['rollout_auto_sr_pct']}%`** (`Premature Stop = {r2v['rollout_premature_stop_pct']}%`, `{r2v['total_pairs']}` pairs).",
        "  - **Cumulative Replay Stabilization (`R1 ∪ R2`)**: Because Round 1 slashed `FP_STOP` (`47 → 21`) while exposing `FN_STOP` (`33 → 98`), training Round 2 without Round-1 `FP_STOP` anchors (`O7a_noreplay`) induces stopping-boundary oscillation (`Premature Stop = 75.0%`, `Auto SR = 21.7%`). Aggregating cumulative `FP_STOP` anchors (`68` `FP_STOP` + `48` `FN_STOP` + `154` `COLL_DETOUR` = `270` Train pairs, validated on `106` `R1 ∪ R2` Val pairs) stabilizes Round 2 (`O7_online_dpo_r2`).\n",
        "## 2. Main 4-Group Unseen ObjectNav Comparison (60 Fixed Episodes)\n",
        "| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GROUPS:
        s = summ[g]["overall"]
        lines.append(f"| `{g}` | **{s['autonomous_sr_pct']:.1f}%** | **{s['autonomous_spl_pct']:.1f}%** | {s['oracle_stop_sr_pct']:.1f}% | {s['soft_spl_pct']:.1f}% | {s['mean_final_dtg_m']:.2f} | {s['collisions_per_ep']:.2f} | {s['premature_stop_pct']:.1f}% | {s['avg_latency_s']:.3f} | {s['peak_vram_gb']:.2f} |")
    if norep:
        sn = norep["overall"]
        lines.append(f"| `O7a_r2_noreplay` *(ablation)* | {sn['autonomous_sr_pct']:.1f}% | {sn['autonomous_spl_pct']:.1f}% | {sn['oracle_stop_sr_pct']:.1f}% | {sn['soft_spl_pct']:.1f}% | {sn['mean_final_dtg_m']:.2f} | {sn['collisions_per_ep']:.2f} | {sn['premature_stop_pct']:.1f}% | {sn['avg_latency_s']:.3f} | {sn['peak_vram_gb']:.2f} |")

    lines += [
        "\n## 3. Per-Category Autonomous SR (%) (10 Unseen Episodes / Category)\n",
        "| Category | " + " | ".join(f"`{g}`" for g in GROUPS) + " |",
        "|---|" + "|".join(["---:"] * len(GROUPS)) + "|",
    ]
    for c in CATS:
        lines.append("| **" + CAT_LBL[c] + "** | " + " | ".join(f"{summ[g]['by_category'][c]['autonomous_sr_pct']:.1f}%" for g in GROUPS) + " |")

    o7_fails = [r for r in eps["O7_online_dpo_r2"] if not r["autonomous_success"]]
    prem = [r for r in o7_fails if r["premature_stop"]]
    near_p = [r for r in prem if r["final_dtg"] < 1.0]
    far_p = [r for r in prem if r["final_dtg"] >= 1.0]
    fn_miss = [r for r in o7_fails if not r["premature_stop"] and r["oracle_stop_success"]]
    stuck = [r for r in o7_fails if not r["premature_stop"] and not r["oracle_stop_success"] and r["collisions"] >= 30]
    explore = [r for r in o7_fails if not r["premature_stop"] and not r["oracle_stop_success"] and r["collisions"] < 30]
    lines += [
        "\n## 4. Remaining Failure-Mode Breakdown for `O7_online_dpo_r2` (`18/60` Failed Episodes)",
        f"- **Premature Stop**: `{len(prem)}` episodes (`{len(near_p)}` near-miss `DTG < 1.0m` just outside viewpoint boundary; `{len(far_p)}` far `DTG >= 1.0m` visual confusion / behind-wall).",
        f"- **Missed Stop (`FN_STOP`)**: `{len(fn_miss)}` episodes (reached success region `Oracle SR = 1`, but continued moving past target without outputting `0`).",
        f"- **Furniture / Corner Deadlock (`coll >= 30`, timeout)**: `{len(stuck)}` episodes.",
        f"- **Long-Horizon Exploration Timeout (`coll < 30`)**: `{len(explore)}` episodes.",
    ]
    print(f"O7 Failure Breakdown -> Total={len(o7_fails)} | PremStop={len(prem)} (near={len(near_p)}, far={len(far_p)}) | FN_STOP={len(fn_miss)} | Stuck={len(stuck)} | Timeout={len(explore)}", flush=True)

    with open(os.path.join(OUT_V6, "report_v6_online_dpo.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved report_v6_online_dpo.md", flush=True)


if __name__ == "__main__":
    main()
