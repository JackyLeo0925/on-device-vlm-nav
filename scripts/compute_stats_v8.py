"""v8 Reviewer-Grade Statistical Tests (10,000-resample 95% Bootstrap CI + exact two-sided McNemar test) & HM3D Strict Viewpoint Audit."""
import csv
import json
import math
import os
import sys
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")


def bootstrap_ci(values, n_boot=10000, seed=42, scale=100.0):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1) * scale
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean() * scale), 2), round(float(lo), 2), round(float(hi), 2)


def mcnemar_exact_p(a_ok, b_ok):
    """Exact two-sided McNemar test using exact binomial tail on discordant pairs (n01, n10)."""
    a = np.asarray(a_ok, dtype=int)
    b = np.asarray(b_ok, dtype=int)
    assert len(a) == len(b)
    n10 = int(np.sum((a == 1) & (b == 0)))  # A succeeds, B fails
    n01 = int(np.sum((a == 0) & (b == 1)))  # A fails, B succeeds
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, float(p)), n10, n01


def load_rcad_groups():
    """Load per-episode binary SR and SPL arrays aligned by episode_id for ReplicaCAD (N=60)."""
    groups = {}
    v6_csv = os.path.join(OUT_V6, "v6_per_episode.csv")
    if not os.path.exists(v6_csv):
        v6_csv = os.path.join(ROOT, "results", "v6_per_episode.csv")
    with open(v6_csv) as f:
        for r in csv.DictReader(f):
            g = r["Group"]
            groups.setdefault(g, {})[r["Episode_ID"]] = {
                "sr": int(r["Auto_Success"]),
                "spl": float(r["Auto_SPL"]),
            }
    # Load O7a_r2_noreplay from v6 eval JSON if present
    o7a_ep_path = os.path.join(OUT_V6, "eval", "O7a_online_dpo_r2_noreplay", "episodes_results.json")
    if os.path.exists(o7a_ep_path):
        groups["O7a_r2_noreplay"] = {
            r["episode_id"]: {"sr": int(r["autonomous_success"]), "spl": float(r["autonomous_spl"])}
            for r in json.load(open(o7a_ep_path))
        }
    # Also load v8 ablations (A1_no_nll_anchor, A2_uniform_weights, O7a_matched_steps if present)
    for g in ("A1_no_nll_anchor", "A2_uniform_weights", "O7a_matched_steps"):
        s_path = os.path.join(OUT_V8, "rcad_eval", g, "summary.json")
        if os.path.exists(s_path):
            data = json.load(open(s_path))
            groups[g] = {
                r["episode_id"]: {
                    "sr": int(r["autonomous_success"]),
                    "spl": float(r["autonomous_spl"]),
                }
                for r in data["results"]
            }
    return groups


def load_hm3d_v8():
    csv_path = os.path.join(OUT_V8, "hm3d_v8_250_per_episode.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(ROOT, "results", "hm3d_v8_250_per_episode.csv")
    rows = list(csv.DictReader(open(csv_path)))
    by_group = {}
    for r in rows:
        by_group.setdefault(r["Group"], {})[r["Episode_ID"]] = r
    return by_group


def main():
    os.makedirs(OUT_V8, exist_ok=True)
    rcad = load_rcad_groups()
    hm3d = load_hm3d_v8()

    # -------------------------------------------------------------------------
    # 1. 95% Bootstrap CIs (10,000 resamples, seed=42)
    # -------------------------------------------------------------------------
    ci_rows = []
    rcad_eids = sorted(rcad["O7_online_dpo_r2"].keys())
    for g in ["O4_sft_v5", "O5_offline_dpo", "O6_online_dpo_r1", "O7a_r2_noreplay", "A1_no_nll_anchor", "A2_uniform_weights", "O7_online_dpo_r2"]:
        if g not in rcad:
            continue
        srs = [rcad[g][e]["sr"] for e in rcad_eids]
        spls = [rcad[g][e]["spl"] for e in rcad_eids]
        sr_m, sr_lo, sr_hi = bootstrap_ci(srs, 10000, 42, 100.0)
        spl_m, spl_lo, spl_hi = bootstrap_ci(spls, 10000, 42, 100.0)
        ci_rows.append({
            "Benchmark": "ReplicaCAD (N=60)",
            "Subset": "Overall",
            "Group": g,
            "N": len(rcad_eids),
            "Auto_SR_pct": sr_m,
            "Auto_SR_CI95": f"[{sr_lo:.1f}, {sr_hi:.1f}]",
            "Auto_SPL_pct": spl_m,
            "Auto_SPL_CI95": f"[{spl_lo:.1f}, {spl_hi:.1f}]",
        })

    hm3d_eids = sorted(hm3d["H7_online_dpo_r2_250"].keys())
    hm3d_subsets = [
        ("Overall", lambda r: True),
        ("In-Taxonomy (4)", lambda r: r["Taxonomy"] == "in_taxonomy"),
        ("Open-Vocab (2)", lambda r: r["Taxonomy"] == "open_vocab"),
        ("Cross-Floor", lambda r: r["Floor_Type"] == "cross_floor"),
    ]
    for sub_name, pred in hm3d_subsets:
        sub_eids = [e for e in hm3d_eids if pred(hm3d["H7_online_dpo_r2_250"][e])]
        for g in ["H4_sft_v5_250", "H5_offline_dpo_250", "H7_online_dpo_r2_250"]:
            srs = [int(hm3d[g][e]["Auto_Success"]) for e in sub_eids]
            spls = [float(hm3d[g][e]["Auto_SPL"]) for e in sub_eids]
            sr_m, sr_lo, sr_hi = bootstrap_ci(srs, 10000, 42, 100.0)
            spl_m, spl_lo, spl_hi = bootstrap_ci(spls, 10000, 42, 100.0)
            ci_rows.append({
                "Benchmark": "HM3D-v2 250-step",
                "Subset": sub_name,
                "Group": g,
                "N": len(sub_eids),
                "Auto_SR_pct": sr_m,
                "Auto_SR_CI95": f"[{sr_lo:.1f}, {sr_hi:.1f}]",
                "Auto_SPL_pct": spl_m,
                "Auto_SPL_CI95": f"[{spl_lo:.1f}, {spl_hi:.1f}]",
            })

    # -------------------------------------------------------------------------
    # 2. Exact Two-Sided McNemar Tests
    # -------------------------------------------------------------------------
    mcnemar_rows = []
    rcad_pairs = [
        ("O7_online_dpo_r2", "O4_sft_v5", "O7 vs O4 (SFT)"),
        ("O7_online_dpo_r2", "O5_offline_dpo", "O7 vs O5 (Offline DPO)"),
        ("O7_online_dpo_r2", "O7a_r2_noreplay", "O7 vs O7a (No Replay)"),
        ("O7_online_dpo_r2", "A1_no_nll_anchor", "O7 vs A1 (No NLL Anchor)"),
    ]
    for ga, gb, lbl in rcad_pairs:
        if ga in rcad and gb in rcad:
            a = [rcad[ga][e]["sr"] for e in rcad_eids]
            b = [rcad[gb][e]["sr"] for e in rcad_eids]
            p, n10, n01 = mcnemar_exact_p(a, b)
            mcnemar_rows.append({
                "Benchmark": "ReplicaCAD (N=60)",
                "Subset": "Overall",
                "Comparison": lbl,
                "N": len(rcad_eids),
                "A_SR_pct": round(100.0 * sum(a) / len(a), 2),
                "B_SR_pct": round(100.0 * sum(b) / len(b), 2),
                "Delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2),
                "n10_A_only": n10,
                "n01_B_only": n01,
                "McNemar_exact_p": round(p, 6),
                "Significant_005": p < 0.05,
            })

    for sub_name, pred in hm3d_subsets:
        sub_eids = [e for e in hm3d_eids if pred(hm3d["H7_online_dpo_r2_250"][e])]
        for gb, lbl in [("H4_sft_v5_250", "H7 vs H4 (SFT)"), ("H5_offline_dpo_250", "H7 vs H5 (Offline DPO)")]:
            a = [int(hm3d["H7_online_dpo_r2_250"][e]["Auto_Success"]) for e in sub_eids]
            b = [int(hm3d[gb][e]["Auto_Success"]) for e in sub_eids]
            p, n10, n01 = mcnemar_exact_p(a, b)
            mcnemar_rows.append({
                "Benchmark": "HM3D-v2 250-step",
                "Subset": sub_name,
                "Comparison": lbl,
                "N": len(sub_eids),
                "A_SR_pct": round(100.0 * sum(a) / len(a), 2),
                "B_SR_pct": round(100.0 * sum(b) / len(b), 2),
                "Delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2),
                "n10_A_only": n10,
                "n01_B_only": n01,
                "McNemar_exact_p": round(p, 6),
                "Significant_005": p < 0.05,
            })

    with open(os.path.join(OUT_V8, "v8_statistical_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mcnemar_rows[0].keys()))
        w.writeheader()
        w.writerows(mcnemar_rows)

    with open(os.path.join(OUT_V8, "v8_statistical_tests.json"), "w") as f:
        json.dump({"bootstrap_ci_95": ci_rows, "mcnemar_exact_tests": mcnemar_rows}, f, indent=2)

    # -------------------------------------------------------------------------
    # 3. HM3D Strict Official Viewpoint Audit (DTG <= 0.35m vs goal_center fallback)
    # -------------------------------------------------------------------------
    audit = {}
    for g in ["H4_sft_v5_250", "H5_offline_dpo_250", "H7_online_dpo_r2_250"]:
        eps_g = list(hm3d[g].values())
        n = len(eps_g)
        total_succ = [r for r in eps_g if int(r["Auto_Success"]) == 1]
        strict_vp_035 = [r for r in total_succ if float(r["Final_DTG_m"]) <= 0.35]
        strict_vp_025 = [r for r in total_succ if float(r["Final_DTG_m"]) <= 0.25]
        fallback_only = [r for r in total_succ if float(r["Final_DTG_m"]) > 0.35]
        audit[g] = {
            "num_episodes": n,
            "reported_auto_sr_count": len(total_succ),
            "reported_auto_sr_pct": round(100.0 * len(total_succ) / n, 2),
            "strict_viewpoint_dtg_le_035_count": len(strict_vp_035),
            "strict_viewpoint_dtg_le_035_pct": round(100.0 * len(strict_vp_035) / n, 2),
            "strict_viewpoint_dtg_le_025_count": len(strict_vp_025),
            "strict_viewpoint_dtg_le_025_pct": round(100.0 * len(strict_vp_025) / n, 2),
            "fallback_only_count": len(fallback_only),
            "fallback_only_episodes": [
                {"episode_id": r["Episode_ID"], "category": r["HM3D_Category"], "final_dtg_m": float(r["Final_DTG_m"])}
                for r in fallback_only
            ],
        }
    with open(os.path.join(OUT_V8, "v8_strict_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)

    print("=== BOOTSTRAP 95% CI ===")
    for r in ci_rows:
        print(f"  {r['Benchmark']:18s} | {r['Subset']:15s} | {r['Group']:22s} | SR={r['Auto_SR_pct']:5.1f}% {r['Auto_SR_CI95']} | SPL={r['Auto_SPL_pct']:5.1f}% {r['Auto_SPL_CI95']}")
    print("\n=== MCNEMAR EXACT P-VALUES ===")
    for r in mcnemar_rows:
        print(f"  {r['Benchmark']:18s} | {r['Subset']:15s} | {r['Comparison']:25s} | {r['A_SR_pct']:5.1f}% vs {r['B_SR_pct']:5.1f}% (n10={r['n10_A_only']:2d}, n01={r['n01_B_only']:2d}) | p={r['McNemar_exact_p']:.6f}")
    print("\n=== HM3D STRICT VIEWPOINT AUDIT ===")
    for g, d in audit.items():
        print(f"  {g:22s}: Reported={d['reported_auto_sr_count']}/120 ({d['reported_auto_sr_pct']}%) | Strict VP<=0.35m={d['strict_viewpoint_dtg_le_035_count']}/120 ({d['strict_viewpoint_dtg_le_035_pct']}%) | Strict VP<=0.25m={d['strict_viewpoint_dtg_le_025_count']}/120 ({d['strict_viewpoint_dtg_le_025_pct']}%) | Fallback-only={d['fallback_only_count']}")


if __name__ == "__main__":
    main()
