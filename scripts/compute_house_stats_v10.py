"""v10 Part B: House-Level Cluster Bootstrap (35 houses, 10,000 resamples), Per-House Win/Tie/Loss + Wilcoxon,
Leave-One-House-Out (LOHO) robustness, and Holm-Bonferroni multiple-comparison correction with Cohen's h.
"""
import csv
import json
import math
import os
import sys
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from scripts.compute_stats_v8 import bootstrap_ci, mcnemar_exact_p

OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V9 = os.path.join(ROOT, "results", "v9_external_baselines")
OUT_V10 = os.path.join(ROOT, "results", "v10_mechanism_stats")
os.makedirs(OUT_V10, exist_ok=True)


def cohens_h(p1, p2):
    """Cohen's h effect size for two proportions p1, p2 in [0, 1]."""
    p1 = min(max(float(p1), 0.0), 1.0)
    p2 = min(max(float(p2), 0.0), 1.0)
    return round(2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2)), 4)


def holm_bonferroni(p_values):
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def house_cluster_bootstrap(by_house_vals, n_boot=10000, seed=42, scale=100.0):
    """Cluster bootstrap resampling whole houses (scenes) with replacement, preserving exact episode counts per sampled house."""
    houses = sorted(by_house_vals.keys())
    n_h = len(houses)
    # Pre-store sums and counts per house for vectorized fast cluster bootstrap
    sums = np.array([sum(by_house_vals[h]) for h in houses], dtype=float)
    cnts = np.array([len(by_house_vals[h]) for h in houses], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_h, size=(n_boot, n_h))
    boot_means = (sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)) * scale
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    point = float(sums.sum() / cnts.sum()) * scale
    return round(point, 2), round(float(lo), 2), round(float(hi), 2)


def main():
    # Load v9_per_episode.csv (contains all 5 groups on the exact 120 HM3D-v2 250-step episodes across 35 houses)
    rows = list(csv.DictReader(open(os.path.join(OUT_V9, "v9_per_episode.csv"))))
    hm3d_groups = ["B1_vlmnav_7b", "B2_frontier_owlv2", "H4_sft_v5_250", "H5_offline_dpo_250", "H7_online_dpo_r2_250"]
    ep_by_g = {g: {} for g in hm3d_groups}
    for r in rows:
        if r["Group"] in ep_by_g:
            ep_by_g[r["Group"]][r["Episode_ID"]] = r

    eids = sorted(ep_by_g["H7_online_dpo_r2_250"].keys())
    houses = sorted({ep_by_g["H7_online_dpo_r2_250"][e]["Scene"] for e in eids})
    assert len(eids) == 120 and len(houses) == 35, f"Expected 120 eps / 35 houses, got {len(eids)} / {len(houses)}"

    # 1. Episode-Level vs. House-Level Cluster Bootstrap 95% CI
    boot_rows = []
    for g in hm3d_groups:
        sr_all = [int(ep_by_g[g][e]["Auto_Success"]) for e in eids]
        spl_all = [float(ep_by_g[g][e]["Auto_SPL"]) for e in eids]
        ep_sr_m, ep_sr_lo, ep_sr_hi = bootstrap_ci(sr_all, 10000, 42, 100.0)
        ep_spl_m, ep_spl_lo, ep_spl_hi = bootstrap_ci(spl_all, 10000, 42, 100.0)

        sr_by_h = {h: [] for h in houses}
        spl_by_h = {h: [] for h in houses}
        for e in eids:
            h = ep_by_g[g][e]["Scene"]
            sr_by_h[h].append(int(ep_by_g[g][e]["Auto_Success"]))
            spl_by_h[h].append(float(ep_by_g[g][e]["Auto_SPL"]))
        cl_sr_m, cl_sr_lo, cl_sr_hi = house_cluster_bootstrap(sr_by_h, 10000, 42, 100.0)
        cl_spl_m, cl_spl_lo, cl_spl_hi = house_cluster_bootstrap(spl_by_h, 10000, 42, 100.0)

        boot_rows.append({
            "Group": g,
            "N_Episodes": len(eids),
            "N_Houses": len(houses),
            "Auto_SR_pct": ep_sr_m,
            "Ep_Bootstrap_SR_CI95": f"[{ep_sr_lo:.1f}, {ep_sr_hi:.1f}]",
            "House_Cluster_SR_CI95": f"[{cl_sr_lo:.1f}, {cl_sr_hi:.1f}]",
            "Auto_SPL_pct": ep_spl_m,
            "Ep_Bootstrap_SPL_CI95": f"[{ep_spl_lo:.1f}, {ep_spl_hi:.1f}]",
            "House_Cluster_SPL_CI95": f"[{cl_spl_lo:.1f}, {cl_spl_hi:.1f}]",
        })

    with open(os.path.join(OUT_V10, "v10_house_bootstrap.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    # 2. Per-House Win / Tie / Loss + Paired Wilcoxon Signed-Rank Test + Leave-One-House-Out (LOHO)
    h7_house_sr = {}
    for h in houses:
        h_eids = [e for e in eids if ep_by_g["H7_online_dpo_r2_250"][e]["Scene"] == h]
        h7_house_sr[h] = float(np.mean([int(ep_by_g["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in h_eids]))

    house_wtl = {}
    for base in ["H4_sft_v5_250", "H5_offline_dpo_250", "B1_vlmnav_7b", "B2_frontier_owlv2"]:
        wins, ties, losses = 0, 0, 0
        diffs = []
        for h in houses:
            h_eids = [e for e in eids if ep_by_g[base][e]["Scene"] == h]
            b_sr = float(np.mean([int(ep_by_g[base][e]["Auto_Success"]) for e in h_eids]))
            d = h7_house_sr[h] - b_sr
            diffs.append(d)
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
        # Two-sided paired Wilcoxon signed-rank test on per-house SR differences
        nonzero = [d for d in diffs if abs(d) > 1e-9]
        if nonzero:
            w_stat, w_p = wilcoxon(nonzero, alternative="two-sided")
            w_p = float(w_p)
        else:
            w_stat, w_p = 0.0, 1.0
        house_wtl[base] = {
            "houses_win": wins,
            "houses_tie": ties,
            "houses_loss": losses,
            "mean_house_sr_diff_pp": round(100.0 * float(np.mean(diffs)), 2),
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p": round(w_p, 6),
        }

    # LOHO (Leave-One-House-Out) for H7
    loho_srs = []
    for drop_h in houses:
        kept = [int(ep_by_g["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in eids if ep_by_g["H7_online_dpo_r2_250"][e]["Scene"] != drop_h]
        loho_srs.append((drop_h, round(100.0 * float(np.mean(kept)), 2)))
    loho_min_h, loho_min_v = min(loho_srs, key=lambda x: x[1])
    loho_max_h, loho_max_v = max(loho_srs, key=lambda x: x[1])

    robustness = {
        "n_houses": len(houses),
        "n_episodes": len(eids),
        "h7_overall_sr_pct": round(100.0 * float(np.mean([int(ep_by_g["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in eids])), 2),
        "loho_min_sr_pct": loho_min_v,
        "loho_min_dropped_house": loho_min_h,
        "loho_max_sr_pct": loho_max_v,
        "loho_max_dropped_house": loho_max_h,
        "house_win_tie_loss": house_wtl,
    }
    with open(os.path.join(OUT_V10, "v10_house_robustness.json"), "w") as f:
        json.dump(robustness, f, indent=2)

    # 3. Holm-Bonferroni Multiple-Comparison Correction & Cohen's h
    # Load ReplicaCAD per-episode results for Primary & Secondary families
    rcad = {}
    with open(os.path.join(OUT_V6, "v6_per_episode.csv")) as f:
        for r in csv.DictReader(f):
            rcad.setdefault(r["Group"], {})[r["Episode_ID"]] = int(r["Auto_Success"])
    rcad["O7a_r2_noreplay"] = {
        r["episode_id"]: int(r["autonomous_success"])
        for r in json.load(open(os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "episodes_results.json")))
    }
    rcad["A1_no_nll_anchor"] = {
        r["episode_id"]: int(r["autonomous_success"])
        for r in json.load(open(os.path.join(OUT_V8, "rcad_eval", "A1_no_nll_anchor", "summary.json")))["results"]
    }
    rcad_eids = sorted(rcad["O7_online_dpo_r2"].keys())

    def make_test_row(family, bench, subset, comp, a_arr, b_arr):
        p_raw, n10, n01 = mcnemar_exact_p(a_arr, b_arr)
        pa, pb = float(np.mean(a_arr)), float(np.mean(b_arr))
        return {
            "Family": family,
            "Benchmark": bench,
            "Subset": subset,
            "Comparison": comp,
            "N": len(a_arr),
            "A_SR_pct": round(100.0 * pa, 2),
            "B_SR_pct": round(100.0 * pb, 2),
            "Delta_SR_pp": round(100.0 * (pa - pb), 2),
            "Cohens_h": cohens_h(pa, pb),
            "Discordant_n10_n01": f"{n10}/{n01}",
            "p_raw": round(p_raw, 6),
        }

    primary_rows = []
    # HM3D Overall (4 primary comparisons)
    a_h7 = [int(ep_by_g["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in eids]
    for gb, lbl in [
        ("H4_sft_v5_250", "H7 vs H4 (SFT)"),
        ("H5_offline_dpo_250", "H7 vs H5 (Offline DPO)"),
        ("B1_vlmnav_7b", "H7 vs B1 (VLMnav-7B)"),
        ("B2_frontier_owlv2", "H7 vs B2 (Frontier-OWLv2)"),
    ]:
        b_arr = [int(ep_by_g[gb][e]["Auto_Success"]) for e in eids]
        primary_rows.append(make_test_row("Primary_Confirmatory", "HM3D-v2 (250-step)", "Overall", lbl, a_h7, b_arr))

    # ReplicaCAD Overall (3 primary comparisons: O7 vs O4, O5, O7a)
    a_o7 = [rcad["O7_online_dpo_r2"][e] for e in rcad_eids]
    for gb, lbl in [
        ("O4_sft_v5", "O7 vs O4 (SFT)"),
        ("O5_offline_dpo", "O7 vs O5 (Offline DPO)"),
        ("O7a_r2_noreplay", "O7 vs O7a (No Replay)"),
    ]:
        b_arr = [rcad[gb][e] for e in rcad_eids]
        primary_rows.append(make_test_row("Primary_Confirmatory", "ReplicaCAD (N=60)", "Overall", lbl, a_o7, b_arr))

    p_holm_prim = holm_bonferroni([r["p_raw"] for r in primary_rows])
    for r, ph in zip(primary_rows, p_holm_prim):
        r["p_holm"] = ph
        r["Significant_Holm_005"] = ph < 0.05

    # Secondary / Ablation Family
    secondary_rows = [
        make_test_row(
            "Secondary_Ablation", "ReplicaCAD (N=60)", "Overall", "O7 vs A1 (No NLL Anchor)",
            a_o7, [rcad["A1_no_nll_anchor"][e] for e in rcad_eids]
        )
    ]
    for sub_name, pred in [
        ("Open-Vocab (2)", lambda r: r["Taxonomy"] == "open_vocab"),
        ("Cross-Floor", lambda r: r["Floor_Type"] == "cross_floor"),
    ]:
        sub_eids = [e for e in eids if pred(ep_by_g["H7_online_dpo_r2_250"][e])]
        a_sub = [int(ep_by_g["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in sub_eids]
        for gb, lbl in [
            ("H4_sft_v5_250", "H7 vs H4 (SFT)"),
            ("H5_offline_dpo_250", "H7 vs H5 (Offline DPO)"),
            ("B1_vlmnav_7b", "H7 vs B1 (VLMnav-7B)"),
            ("B2_frontier_owlv2", "H7 vs B2 (Frontier-OWLv2)"),
        ]:
            b_sub = [int(ep_by_g[gb][e]["Auto_Success"]) for e in sub_eids]
            secondary_rows.append(make_test_row("Secondary_Ablation", "HM3D-v2 (250-step)", sub_name, lbl, a_sub, b_sub))

    p_holm_sec = holm_bonferroni([r["p_raw"] for r in secondary_rows])
    for r, ph in zip(secondary_rows, p_holm_sec):
        r["p_holm"] = ph
        r["Significant_Holm_005"] = ph < 0.05

    all_holm = primary_rows + secondary_rows
    with open(os.path.join(OUT_V10, "v10_holm_corrected_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_holm[0].keys()))
        w.writeheader()
        w.writerows(all_holm)

    print("=== HOUSE-LEVEL CLUSTER BOOTSTRAP (35 HOUSES, 10,000 RESAMPLES) ===")
    for r in boot_rows:
        print(f"  {r['Group']:22s} | SR={r['Auto_SR_pct']:5.1f}% EpCI={r['Ep_Bootstrap_SR_CI95']} HouseCI={r['House_Cluster_SR_CI95']} | SPL={r['Auto_SPL_pct']:5.1f}% EpCI={r['Ep_Bootstrap_SPL_CI95']} HouseCI={r['House_Cluster_SPL_CI95']}")
    print(f"\n=== LOHO ROBUSTNESS (H7 Overall={robustness['h7_overall_sr_pct']}%) ===")
    print(f"  LOHO Range: [{loho_min_v:.2f}%, {loho_max_v:.2f}%] (min drop={loho_min_h}, max drop={loho_max_h})")
    print("=== PER-HOUSE WIN / TIE / LOSS (35 HOUSES) ===")
    for b, d in house_wtl.items():
        print(f"  H7 vs {b:20s}: Win={d['houses_win']:2d} / Tie={d['houses_tie']:2d} / Loss={d['houses_loss']:2d} | Mean House Δ={d['mean_house_sr_diff_pp']:+5.2f}pp | Wilcoxon p={d['wilcoxon_p']:.6f}")
    print("\n=== HOLM-BONFERRONI CORRECTED TESTS ===")
    for r in all_holm:
        print(f"  [{r['Family']:20s}] {r['Benchmark']:18s} {r['Subset']:14s} {r['Comparison']:26s} | Δ={r['Delta_SR_pp']:+5.1f}pp | h={r['Cohens_h']:+.3f} | p_raw={r['p_raw']:.6f} | p_holm={r['p_holm']:.6f} | sig={r['Significant_Holm_005']}")


if __name__ == "__main__":
    main()
