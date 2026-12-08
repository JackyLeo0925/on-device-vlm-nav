"""v12 Part A: HM3D-v2 500-episode (36 houses) summary, category breakdown,
per-episode export, house-cluster bootstrap (36 houses, 10k resamples),
Win/Tie/Loss, paired Wilcoxon, McNemar + Holm-Bonferroni correction,
and 300-DPI scaling figure (v12_hm3d_500_scaling.png).
"""
import csv
import json
import math
import os
import sys
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from scripts.compute_stats_v8 import bootstrap_ci, mcnemar_exact_p
from scripts.compute_house_stats_v10 import cohens_h, house_cluster_bootstrap


def holm_bonferroni(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def finite_mean(vals):
    fvals = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.mean(fvals)) if fvals else float("nan")

OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V10 = os.path.join(ROOT, "results", "v10_mechanism_stats")
OUT_V12 = os.path.join(ROOT, "results", "v12_hm3d500_vlfm")
FIG_DIR = os.path.join(OUT_V12, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

GROUPS = ["H4_sft_v5_500", "H5_offline_dpo_500", "H7_online_dpo_r2_500"]
LABELS = {
    "H4_sft_v5_500": "H4: SFT (v5)",
    "H5_offline_dpo_500": "H5: Offline DPO",
    "H7_online_dpo_r2_500": "H7: Online DPO R2+Replay (Ours)",
}
SHORT_LABELS = {
    "H4_sft_v5_500": "H4 (SFT)",
    "H5_offline_dpo_500": "H5 (Offline DPO)",
    "H7_online_dpo_r2_500": "H7 (Online DPO R2)",
}
COLORS = {
    "H4_sft_v5_500": "#1f77b4",
    "H5_offline_dpo_500": "#ff7f0e",
    "H7_online_dpo_r2_500": "#2ca02c",
}
CAT_ORDER = [
    ("chair", "In-Taxonomy"),
    ("couch", "In-Taxonomy"),
    ("plant", "In-Taxonomy"),
    ("tv_monitor", "In-Taxonomy"),
    ("bed", "Open-Vocab"),
    ("toilet", "Open-Vocab"),
]
V8_GROUP_MAP = {
    "H4_sft_v5_500": "H4_sft_v5_250",
    "H5_offline_dpo_500": "H5_offline_dpo_250",
    "H7_online_dpo_r2_500": "H7_online_dpo_r2_250",
}


def paired_house_cluster_diff_ci(by_house_a, by_house_b, n_boot=10000, seed=42, scale=100.0):
    houses = sorted(by_house_a.keys())
    n_h = len(houses)
    sums_a = np.array([sum(by_house_a[h]) for h in houses], dtype=float)
    sums_b = np.array([sum(by_house_b[h]) for h in houses], dtype=float)
    cnts = np.array([len(by_house_a[h]) for h in houses], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_h, size=(n_boot, n_h))
    tot_c = cnts[idx].sum(axis=1)
    diff_boot = ((sums_a[idx].sum(axis=1) - sums_b[idx].sum(axis=1)) / tot_c) * scale
    obs = ((sums_a.sum() - sums_b.sum()) / cnts.sum()) * scale
    lo, hi = np.percentile(diff_boot, [2.5, 97.5])
    return round(float(obs), 2), round(float(lo), 2), round(float(hi), 2)


def load_data():
    ref = json.load(open(os.path.join(OUT_V12, "hm3d_test_500.json")))["episodes"]
    data = {}
    for g in GROUPS:
        eps = json.load(open(os.path.join(OUT_V12, "eval", g, "episodes_results.json")))
        assert len(eps) == 500, f"{g} has {len(eps)} != 500"
        data[g] = {e["episode_id"]: e for e in eps}
    eids = [f"hm3d500_{i:03d}" for i in range(len(ref))]
    for g in GROUPS:
        assert set(data[g].keys()) == set(eids)
    return eids, data


def subset_eids(eids, ref_dict):
    return [
        ("Overall (500)", eids),
        ("In-Taxonomy (4)", [e for e in eids if ref_dict[e]["taxonomy_group"] == "in_taxonomy"]),
        ("Open-Vocab (2)", [e for e in eids if ref_dict[e]["taxonomy_group"] == "open_vocab"]),
        ("Same-Floor", [e for e in eids if ref_dict[e]["floor_type"] == "same_floor"]),
        ("Cross-Floor", [e for e in eids if ref_dict[e]["floor_type"] == "cross_floor"]),
    ]


def group_house_dict(data_g, sub_ids, field):
    by_h = {}
    for e in sub_ids:
        h = data_g[e]["scene_id"]
        by_h.setdefault(h, []).append(float(data_g[e][field]))
    return by_h


def main():
    eids, data = load_data()
    ref_g = data["H7_online_dpo_r2_500"]
    all_houses = sorted({ref_g[e]["scene_id"] for e in eids})
    assert len(all_houses) == 36, f"Expected 36 houses, got {len(all_houses)}"

    # 1. Per-episode CSV
    per_ep_path = os.path.join(OUT_V12, "hm3d_500_per_episode.csv")
    per_ep_fields = [
        "Group", "Episode_ID", "Scene", "HM3D_Category", "Prompt_Category",
        "Taxonomy", "Floor_Type", "Delta_Y_m", "Geo_Start_m", "Steps",
        "First_Reach_Step", "Auto_Success", "Auto_SPL", "Oracle_Success",
        "Oracle_SPL", "Soft_SPL", "Final_DTG_m", "Min_DTG_m",
        "Collisions", "Premature_Stop",
    ]
    with open(per_ep_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_ep_fields)
        w.writeheader()
        for g in GROUPS:
            for e in eids:
                r = data[g][e]
                w.writerow({
                    "Group": g,
                    "Episode_ID": r["episode_id"],
                    "Scene": r["scene_id"],
                    "HM3D_Category": r["hm3d_category"],
                    "Prompt_Category": r["prompt_category"],
                    "Taxonomy": r["taxonomy_group"],
                    "Floor_Type": r["floor_type"],
                    "Delta_Y_m": round(float(r["delta_y_m"]), 4),
                    "Geo_Start_m": round(float(r["geo_start"]), 4),
                    "Steps": int(r["steps"]),
                    "First_Reach_Step": "" if r.get("first_reach_step") is None else int(r["first_reach_step"]),
                    "Auto_Success": int(r["autonomous_success"]),
                    "Auto_SPL": round(float(r["autonomous_spl"]), 6),
                    "Oracle_Success": int(r["oracle_stop_success"]),
                    "Oracle_SPL": round(float(r["oracle_stop_spl"]), 6),
                    "Soft_SPL": round(float(r["soft_spl"]), 6),
                    "Final_DTG_m": round(float(r["final_dtg"]), 4),
                    "Min_DTG_m": round(float(r["min_dtg"]), 4),
                    "Collisions": int(r["collisions"]),
                    "Premature_Stop": int(r["premature_stop"]),
                })

    # 2. Summary CSV (with 36-house cluster bootstrap 95% CI)
    subsets = subset_eids(eids, ref_g)
    summary_rows = []
    overall_boot = {}
    for sub_name, sub_ids in subsets:
        n_sub = len(sub_ids)
        sub_houses = sorted({ref_g[e]["scene_id"] for e in sub_ids})
        for g in GROUPS:
            rows = [data[g][e] for e in sub_ids]
            sr_by_h = group_house_dict(data[g], sub_ids, "autonomous_success")
            spl_by_h = group_house_dict(data[g], sub_ids, "autonomous_spl")
            cl_sr_m, cl_sr_lo, cl_sr_hi = house_cluster_bootstrap(sr_by_h, 10000, 42, 100.0)
            cl_spl_m, cl_spl_lo, cl_spl_hi = house_cluster_bootstrap(spl_by_h, 10000, 42, 100.0)
            if sub_name == "Overall (500)":
                ep_sr_m, ep_sr_lo, ep_sr_hi = bootstrap_ci([int(r["autonomous_success"]) for r in rows], 10000, 42, 100.0)
                ep_spl_m, ep_spl_lo, ep_spl_hi = bootstrap_ci([float(r["autonomous_spl"]) for r in rows], 10000, 42, 100.0)
                overall_boot[g] = {
                    "sr": cl_sr_m, "cl_sr_ci": (cl_sr_lo, cl_sr_hi), "ep_sr_ci": (ep_sr_lo, ep_sr_hi),
                    "spl": cl_spl_m, "cl_spl_ci": (cl_spl_lo, cl_spl_hi), "ep_spl_ci": (ep_spl_lo, ep_spl_hi),
                }
            summary_rows.append({
                "Subset": sub_name,
                "Group": g,
                "N": n_sub,
                "N_Houses": len(sub_houses),
                "Auto_SR_pct": round(100.0 * float(np.mean([r["autonomous_success"] for r in rows])), 2),
                "House_Cluster_SR_CI95": f"[{cl_sr_lo:.2f}, {cl_sr_hi:.2f}]",
                "Auto_SPL_pct": round(100.0 * float(np.mean([r["autonomous_spl"] for r in rows])), 2),
                "House_Cluster_SPL_CI95": f"[{cl_spl_lo:.2f}, {cl_spl_hi:.2f}]",
                "Oracle_SR_pct": round(100.0 * float(np.mean([r["oracle_stop_success"] for r in rows])), 2),
                "Oracle_SPL_pct": round(100.0 * float(np.mean([r["oracle_stop_spl"] for r in rows])), 2),
                "Soft_SPL_pct": round(100.0 * float(np.mean([r["soft_spl"] for r in rows])), 2),
                "Final_DTG_m": round(finite_mean([r["final_dtg"] for r in rows]), 3),
                "Min_DTG_m": round(float(np.mean([r["min_dtg"] for r in rows])), 3),
                "Collisions_per_ep": round(float(np.mean([r["collisions"] for r in rows])), 3),
                "Premature_Stop_pct": round(100.0 * float(np.mean([r["premature_stop"] for r in rows])), 2),
                "Steps_per_ep": round(float(np.mean([r["steps"] for r in rows])), 2),
            })

    sum_path = os.path.join(OUT_V12, "hm3d_500_summary.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # 3. By-category CSV (with comparison to v8 N=120 250-step)
    v8_cat = {}
    v8_cat_path = os.path.join(OUT_V8, "hm3d_v8_250_by_category.csv")
    if os.path.exists(v8_cat_path):
        with open(v8_cat_path) as f:
            for r in csv.DictReader(f):
                v8_cat[(r["Category"], r["Group"])] = float(r["v8_250_Auto_SR_pct"])

    cat_rows = []
    for cat, split_lbl in CAT_ORDER:
        c_ids = [e for e in eids if ref_g[e]["hm3d_category"] == cat]
        prompt_cat = ref_g[c_ids[0]]["prompt_category"]
        for g in GROUPS:
            rows = [data[g][e] for e in c_ids]
            sr_500 = round(100.0 * float(np.mean([r["autonomous_success"] for r in rows])), 2)
            sr_120 = v8_cat.get((cat, V8_GROUP_MAP[g]), "")
            delta_120 = round(sr_500 - sr_120, 2) if sr_120 != "" else ""
            cat_rows.append({
                "Category": cat,
                "Prompt_Category": prompt_cat,
                "Split": split_lbl,
                "Group": g,
                "N": len(c_ids),
                "v8_120_Auto_SR_pct": sr_120,
                "v12_500_Auto_SR_pct": sr_500,
                "Delta_vs_120_pp": delta_120,
                "Auto_SPL_pct": round(100.0 * float(np.mean([r["autonomous_spl"] for r in rows])), 2),
                "Oracle_SR_pct": round(100.0 * float(np.mean([r["oracle_stop_success"] for r in rows])), 2),
                "Oracle_SPL_pct": round(100.0 * float(np.mean([r["oracle_stop_spl"] for r in rows])), 2),
                "Soft_SPL_pct": round(100.0 * float(np.mean([r["soft_spl"] for r in rows])), 2),
                "Final_DTG_m": round(finite_mean([r["final_dtg"] for r in rows]), 3),
                "Collisions_per_ep": round(float(np.mean([r["collisions"] for r in rows])), 3),
                "Premature_Stop_pct": round(100.0 * float(np.mean([r["premature_stop"] for r in rows])), 2),
                "Steps_per_ep": round(float(np.mean([r["steps"] for r in rows])), 2),
            })

    cat_path = os.path.join(OUT_V12, "hm3d_500_by_category.csv")
    with open(cat_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        w.writeheader()
        w.writerows(cat_rows)

    # 4. Statistical Tests CSV (House-Cluster Bootstrap 95% CI, Win/Tie/Loss, Wilcoxon, McNemar, Holm)
    comparisons = [
        ("Primary_Confirmatory", "Overall (500)", eids, "H7_online_dpo_r2_500", "H4_sft_v5_500", "H7 vs H4 (SFT)"),
        ("Primary_Confirmatory", "Overall (500)", eids, "H7_online_dpo_r2_500", "H5_offline_dpo_500", "H7 vs H5 (Offline DPO)"),
        ("Secondary_Baseline", "Overall (500)", eids, "H4_sft_v5_500", "H5_offline_dpo_500", "H4 (SFT) vs H5 (Offline DPO)"),
    ]
    for sub_name, sub_ids in subsets[1:]:
        comparisons.append(("Secondary_Subgroup", sub_name, sub_ids, "H7_online_dpo_r2_500", "H4_sft_v5_500", "H7 vs H4 (SFT)"))
        comparisons.append(("Secondary_Subgroup", sub_name, sub_ids, "H7_online_dpo_r2_500", "H5_offline_dpo_500", "H7 vs H5 (Offline DPO)"))

    stat_rows = []
    house_diffs_overall = {}
    for fam, sub_name, sub_ids, ga, gb, comp_lbl in comparisons:
        a_sr = [int(data[ga][e]["autonomous_success"]) for e in sub_ids]
        b_sr = [int(data[gb][e]["autonomous_success"]) for e in sub_ids]
        a_spl = [float(data[ga][e]["autonomous_spl"]) for e in sub_ids]
        b_spl = [float(data[gb][e]["autonomous_spl"]) for e in sub_ids]

        sr_h_a = group_house_dict(data[ga], sub_ids, "autonomous_success")
        sr_h_b = group_house_dict(data[gb], sub_ids, "autonomous_success")
        spl_h_a = group_house_dict(data[ga], sub_ids, "autonomous_spl")
        spl_h_b = group_house_dict(data[gb], sub_ids, "autonomous_spl")

        a_m, a_lo, a_hi = house_cluster_bootstrap(sr_h_a, 10000, 42, 100.0)
        b_m, b_lo, b_hi = house_cluster_bootstrap(sr_h_b, 10000, 42, 100.0)
        dsr_m, dsr_lo, dsr_hi = paired_house_cluster_diff_ci(sr_h_a, sr_h_b, 10000, 42, 100.0)
        dspl_m, dspl_lo, dspl_hi = paired_house_cluster_diff_ci(spl_h_a, spl_h_b, 10000, 42, 100.0)

        p_mcn, n10, n01 = mcnemar_exact_p(a_sr, b_sr)
        ch = cohens_h(np.mean(a_sr), np.mean(b_sr))

        sub_houses = sorted(sr_h_a.keys())
        wins, ties, losses = 0, 0, 0
        h_diffs = []
        for h in sub_houses:
            d = float(np.mean(sr_h_a[h]) - np.mean(sr_h_b[h]))
            h_diffs.append((h, d))
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
        if sub_name == "Overall (500)" and comp_lbl in ("H7 vs H4 (SFT)", "H7 vs H5 (Offline DPO)"):
            house_diffs_overall[comp_lbl] = h_diffs

        nz = [d for _, d in h_diffs if abs(d) > 1e-9]
        if nz:
            w_stat, w_p = wilcoxon(nz, alternative="two-sided")
            w_stat, w_p = float(w_stat), float(w_p)
        else:
            w_stat, w_p = 0.0, 1.0

        stat_rows.append({
            "Family": fam,
            "Subset": sub_name,
            "Comparison": comp_lbl,
            "N_Episodes": len(sub_ids),
            "N_Houses": len(sub_houses),
            "A_SR_pct": round(100.0 * float(np.mean(a_sr)), 2),
            "A_House_Cluster_SR_CI95": f"[{a_lo:.2f}, {a_hi:.2f}]",
            "B_SR_pct": round(100.0 * float(np.mean(b_sr)), 2),
            "B_House_Cluster_SR_CI95": f"[{b_lo:.2f}, {b_hi:.2f}]",
            "Delta_SR_pp": dsr_m,
            "Delta_SR_House_Cluster_CI95": f"[{dsr_lo:.2f}, {dsr_hi:.2f}]",
            "A_SPL_pct": round(100.0 * float(np.mean(a_spl)), 2),
            "B_SPL_pct": round(100.0 * float(np.mean(b_spl)), 2),
            "Delta_SPL_pp": dspl_m,
            "Delta_SPL_House_Cluster_CI95": f"[{dspl_lo:.2f}, {dspl_hi:.2f}]",
            "Cohens_h": ch,
            "McNemar_n10_n01": f"{n10}/{n01}",
            "McNemar_p_raw": p_mcn,
            "McNemar_p_holm": 0.0,
            "House_Win_Tie_Loss": f"{wins}/{ties}/{losses}",
            "Mean_House_Delta_SR_pp": round(100.0 * float(np.mean([d for _, d in h_diffs])), 2),
            "Wilcoxon_stat": round(w_stat, 2),
            "Wilcoxon_p_raw": w_p,
            "Wilcoxon_p_holm": 0.0,
            "Significant_Holm_005": False,
        })

    # Apply Holm-Bonferroni within each family
    for fam in sorted({r["Family"] for r in stat_rows}):
        idxs = [i for i, r in enumerate(stat_rows) if r["Family"] == fam]
        mcn_adj = holm_bonferroni([stat_rows[i]["McNemar_p_raw"] for i in idxs])
        wil_adj = holm_bonferroni([stat_rows[i]["Wilcoxon_p_raw"] for i in idxs])
        for k, i in enumerate(idxs):
            stat_rows[i]["McNemar_p_raw"] = f"{stat_rows[i]['McNemar_p_raw']:.3e}"
            stat_rows[i]["McNemar_p_holm"] = f"{mcn_adj[k]:.3e}"
            stat_rows[i]["Wilcoxon_p_raw"] = f"{stat_rows[i]['Wilcoxon_p_raw']:.3e}"
            stat_rows[i]["Wilcoxon_p_holm"] = f"{wil_adj[k]:.3e}"
            stat_rows[i]["Significant_Holm_005"] = (mcn_adj[k] < 0.05) and (wil_adj[k] < 0.05)

    stats_path = os.path.join(OUT_V12, "hm3d_500_stats.csv")
    with open(stats_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)

    # LOHO robustness check
    loho = {}
    for g in GROUPS:
        vals = []
        for drop_h in all_houses:
            kept = [int(data[g][e]["autonomous_success"]) for e in eids if data[g][e]["scene_id"] != drop_h]
            vals.append((drop_h, round(100.0 * float(np.mean(kept)), 2)))
        lo_h, lo_v = min(vals, key=lambda x: x[1])
        hi_h, hi_v = max(vals, key=lambda x: x[1])
        loho[g] = {"min_sr": lo_v, "min_house": lo_h, "max_sr": hi_v, "max_house": hi_h}

    # 5. Plot v12_hm3d_500_scaling.png (300 DPI)
    # Load v10 120-episode house-cluster bootstrap CIs
    v8_boot = {}
    v10_boot_path = os.path.join(OUT_V10, "v10_house_bootstrap.csv")
    with open(v10_boot_path) as f:
        for r in csv.DictReader(f):
            ci_str = r["House_Cluster_SR_CI95"].strip("[]")
            lo, hi = [float(x.strip()) for x in ci_str.split(",")]
            v8_boot[r["Group"]] = (float(r["Auto_SR_pct"]), lo, hi)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)

    # Panel (a): N=120 (35 houses) vs N=500 (36 houses) scaling & CI tightening
    ax = axes[0]
    x = np.arange(len(GROUPS))
    w_bar = 0.34
    sr_120_vals, err_120_lo, err_120_hi = [], [], []
    sr_500_vals, err_500_lo, err_500_hi = [], [], []
    for g in GROUPS:
        m120, lo120, hi120 = v8_boot[V8_GROUP_MAP[g]]
        sr_120_vals.append(m120)
        err_120_lo.append(m120 - lo120)
        err_120_hi.append(hi120 - m120)

        m500 = overall_boot[g]["sr"]
        lo500, hi500 = overall_boot[g]["cl_sr_ci"]
        sr_500_vals.append(m500)
        err_500_lo.append(m500 - lo500)
        err_500_hi.append(hi500 - m500)

    bars1 = ax.bar(
        x - w_bar / 2, sr_120_vals, w_bar,
        color=[COLORS[g] for g in GROUPS], alpha=0.45, edgecolor="black", linewidth=0.8,
        yerr=[err_120_lo, err_120_hi], capsize=4, error_kw={"elinewidth": 1.1, "ecolor": "#444444"},
        label="N=120 (35 houses, v8)"
    )
    bars2 = ax.bar(
        x + w_bar / 2, sr_500_vals, w_bar,
        color=[COLORS[g] for g in GROUPS], alpha=0.95, edgecolor="black", linewidth=0.8,
        yerr=[err_500_lo, err_500_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "black"},
        label="N=500 (36 houses, v12)"
    )
    for i in range(len(GROUPS)):
        ax.text(x[i] - w_bar / 2, sr_120_vals[i] + err_120_hi[i] + 1.2, f"{sr_120_vals[i]:.1f}%",
                ha="center", va="bottom", fontsize=8, color="#333333")
        ax.text(x[i] + w_bar / 2, sr_500_vals[i] + err_500_hi[i] + 1.2, f"{sr_500_vals[i]:.1f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="black")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[g] for g in GROUPS], rotation=10)
    ax.set_ylabel("Autonomous SR (%) ± 95% House-Cluster CI")
    ax.set_ylim(0, 66)
    ax.set_title("(a) Scaling Stability & CI Tightening (120 → 500)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    # Custom legend with neutral gray shades for N=120 vs N=500
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#888888", alpha=0.45, edgecolor="black", label="N=120 (35 houses)"),
        Patch(facecolor="#444444", alpha=0.95, edgecolor="black", label="N=500 (36 houses)"),
    ], loc="upper left", frameon=True)

    # Panel (b): Per-category Auto SR (%) on N=500
    ax = axes[1]
    cats = [c for c, _ in CAT_ORDER]
    xc = np.arange(len(cats))
    wc = 0.26
    cat_lookup = {(r["Category"], r["Group"]): r["v12_500_Auto_SR_pct"] for r in cat_rows}
    for idx_g, g in enumerate(GROUPS):
        vals = [cat_lookup[(c, g)] for c in cats]
        offset = (idx_g - 1) * wc
        ax.bar(xc + offset, vals, wc, color=COLORS[g], alpha=0.9, edgecolor="black", linewidth=0.6, label=SHORT_LABELS[g])
        for j, v in enumerate(vals):
            if g == "H7_online_dpo_r2_500":
                ax.text(xc[j] + offset, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b6e1b")
    ax.axvline(3.5, color="#666666", linestyle=":", linewidth=1.3)
    ax.text(1.5, 68, "In-Taxonomy (4)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#333333")
    ax.text(4.5, 68, "Open-Vocab (2)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#333333")
    ax.set_xticks(xc)
    ax.set_xticklabels(["chair", "couch", "plant", "TV", "bed", "toilet"])
    ax.set_ylabel("Autonomous SR (%)")
    ax.set_ylim(0, 72)
    ax.set_title("(b) Per-Category Auto SR on HM3D-v2 (N=500)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Panel (c): Per-house Delta SR across all 36 houses (H7 - H4)
    ax = axes[2]
    d_h4 = sorted(house_diffs_overall["H7 vs H4 (SFT)"], key=lambda t: t[1])
    vals_h4 = [100.0 * d for _, d in d_h4]
    y_pos = np.arange(len(vals_h4))
    bar_cols = ["#2ca02c" if v > 1e-6 else ("#d62728" if v < -1e-6 else "#999999") for v in vals_h4]
    ax.barh(y_pos, vals_h4, color=bar_cols, alpha=0.88, height=0.78, edgecolor="none")
    ax.axvline(0.0, color="black", linewidth=0.9)
    mean_d = float(np.mean(vals_h4))
    ax.axvline(mean_d, color="#1b6e1b", linestyle="--", linewidth=1.2, label=f"Mean Δ = +{mean_d:.1f} pp")
    r_h4 = [r for r in stat_rows if r["Subset"] == "Overall (500)" and r["Comparison"] == "H7 vs H4 (SFT)"][0]
    r_h5 = [r for r in stat_rows if r["Subset"] == "Overall (500)" and r["Comparison"] == "H7 vs H5 (Offline DPO)"][0]
    ax.text(
        0.97, 0.05,
        f"H7 vs H4: W/T/L = {r_h4['House_Win_Tie_Loss']}\n"
        f"Wilcoxon p = {r_h4['Wilcoxon_p_holm']}\n"
        f"H7 vs H5: W/T/L = {r_h5['House_Win_Tie_Loss']}\n"
        f"Wilcoxon p = {r_h5['Wilcoxon_p_holm']}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_yticks([])
    ax.set_ylabel("36 HM3D-v2 Val Houses (sorted)")
    ax.set_xlabel("Per-House Δ Auto SR: H7 − H4 (pp)")
    ax.set_title("(c) All-36-House Robustness (H7 vs H4)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "v12_hm3d_500_scaling.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("DONE! Generated:")
    for p in [sum_path, cat_path, per_ep_path, stats_path, fig_path]:
        print(" ", p, f"({os.path.getsize(p)} bytes)")
    print("\nLOHO robustness:", json.dumps(loho, indent=2))


if __name__ == "__main__":
    main()
