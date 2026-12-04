"""Generate v5 ObjectNav CSVs, 3 publication-quality 300-DPI figures, and report_v5_objectnav.md."""
import csv
import glob
import json
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim

OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
FIG_DIR = os.path.join(OUT_V5, "figures")

GROUPS = [
    "O0_frontier_geom",
    "O1_3B_free",
    "O2_3B_harness",
    "O3_7B_harness",
    "O4_3B_harness_lora",
]
SHORT = {
    "O0_frontier_geom": "O0: Frontier\nGeom",
    "O1_3B_free": "O1: 3B\nZero-Shot",
    "O2_3B_harness": "O2: 3B +\nHarness",
    "O3_7B_harness": "O3: 7B +\nHarness",
    "O4_3B_harness_lora": "O4: 3B + Harness\n+ LoRA (Merged)",
}
SHORT_1L = {
    "O0_frontier_geom": "O0: Frontier Geom",
    "O1_3B_free": "O1: 3B Zero-Shot",
    "O2_3B_harness": "O2: 3B + Harness",
    "O3_7B_harness": "O3: 7B + Harness",
    "O4_3B_harness_lora": "O4: 3B + Harness + LoRA (Merged)",
}
COLORS = {
    "O0_frontier_geom": "#6c757d",
    "O1_3B_free": "#d62728",
    "O2_3B_harness": "#ff7f0e",
    "O3_7B_harness": "#1f77b4",
    "O4_3B_harness_lora": "#2ca02c",
}
CAT_LABELS = {
    "sofa": "Sofa",
    "chair": "Chair",
    "table": "Table",
    "tv_stand": "TV Stand",
    "potted_plant": "Potted Plant",
    "refrigerator": "Refrigerator",
}


def setup_mpl():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_metrics_overview(summ):
    """Figure 1: 4-panel ObjectNav benchmark comparison (Auto SR/SPL, Oracle SR & Soft-SPL, Collisions, Latency & VRAM)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    x = np.arange(len(GROUPS))
    xlabels = [SHORT[g] for g in GROUPS]
    cols = [COLORS[g] for g in GROUPS]

    # Panel A: Autonomous SR & Autonomous SPL
    ax = axes[0, 0]
    w = 0.36
    auto_sr = [summ[g]["overall"]["autonomous_sr_pct"] for g in GROUPS]
    auto_spl = [summ[g]["overall"]["autonomous_spl_pct"] for g in GROUPS]
    b1 = ax.bar(x - w / 2, auto_sr, w, label="Autonomous SR (%)", color="#2ca02c", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, auto_spl, w, label="Autonomous SPL (%)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, max(max(auto_sr) + 18, 100))
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Autonomous ObjectNav Success & Efficiency", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Oracle-Stop SR & Soft-SPL
    ax = axes[0, 1]
    ora_sr = [summ[g]["overall"]["oracle_stop_sr_pct"] for g in GROUPS]
    soft_spl = [summ[g]["overall"]["soft_spl_pct"] for g in GROUPS]
    b1 = ax.bar(x - w / 2, ora_sr, w, label="Oracle-Stop SR (%)", color="#9467bd", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, soft_spl, w, label="Soft-SPL (%)", color="#17becf", edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, max(max(ora_sr) + 18, 100))
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Exploration Reachability (Oracle SR) & Soft-SPL", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Collisions per Episode & Premature Stop %
    ax = axes[1, 0]
    coll = [summ[g]["overall"]["collisions_per_ep"] for g in GROUPS]
    bars = ax.bar(x, coll, 0.52, color=cols, edgecolor="black", linewidth=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(coll) * 0.02 + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, max(coll) * 1.22 + 2.0)
    ax.set_ylabel("Mean Collisions / Episode")
    ax.set_title("(c) Physical Safety (Lower Collisions = Better)", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: On-Device Cost (Latency vs Peak VRAM)
    ax = axes[1, 1]
    vlm_groups = [g for g in GROUPS if g != "O0_frontier_geom"]
    vx = np.arange(len(vlm_groups))
    vlabels = [SHORT[g] for g in vlm_groups]
    lats = [summ[g]["overall"]["avg_latency_s"] * 1000.0 for g in vlm_groups]  # ms/step
    vrams = [summ[g]["overall"]["peak_vram_gb"] for g in vlm_groups]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b1 = ax.bar(vx - 0.19, lats, 0.35, label="Latency (ms/step)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(vx + 0.19, vrams, 0.35, label="Peak VRAM (GB)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(lats) * 0.025, f"{h:.0f}ms", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b35400")
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(vrams) * 0.025, f"{h:.2f}G", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#104e8b")
    ax.set_xticks(vx)
    ax.set_xticklabels(vlabels)
    ax.set_ylim(0, max(lats) * 1.28)
    ax2.set_ylim(0, max(vrams) * 1.28)
    ax.set_ylabel("Step Latency (ms/step)", color="#b35400")
    ax2.set_ylabel("Peak GPU VRAM (GB)", color="#104e8b")
    ax.set_title("(d) On-Device Compute & Memory Footprint", fontweight="bold", pad=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Coordinate-Free Semantic ObjectNav on ReplicaCAD Unseen Apartments (N = 60 Episodes)", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "objectnav_metrics_v5.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out, flush=True)


def plot_category_sr(summ, cats):
    """Figure 2: Per-category Autonomous SR and Oracle-Stop SR across 6 furniture categories."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    x = np.arange(len(cats))
    clabels = [CAT_LABELS.get(c, c) for c in cats]
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(GROUPS))

    for ax_idx, (metric_key, title) in enumerate([
        ("autonomous_sr_pct", "(a) Autonomous SR (%) by Target Category"),
        ("oracle_stop_sr_pct", "(b) Oracle-Stop SR (%) by Target Category"),
    ]):
        ax = axes[ax_idx]
        for g, off in zip(GROUPS, offsets):
            vals = [summ[g]["by_category"].get(c, {}).get(metric_key, 0.0) for c in cats]
            bars = ax.bar(x + off, vals, w, label=SHORT_1L[g], color=COLORS[g], edgecolor="black", linewidth=0.5)
            for bar in bars:
                h = bar.get_height()
                if h >= 10.0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(clabels, fontsize=9.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5, frameon=True, fontsize=8.8)
    fig.suptitle("Per-Category ObjectNav Performance Across 6 ReplicaCAD Furniture Classes (10 Episodes Each)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    out = os.path.join(FIG_DIR, "objectnav_category_sr_v5.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out, flush=True)


def pick_showcase_episode(eps_list, res_map):
    """Select an unseen episode where O4 succeeds autonomously with saved frames and rich multi-room exploration."""
    def score(e):
        eid = e["episode_id"]
        o4 = res_map["O4_3B_harness_lora"][eid]
        o2 = res_map["O2_3B_harness"][eid]
        o0 = res_map["O0_frontier_geom"][eid]
        fdir = os.path.join(OUT_V5, "eval", "O4_3B_harness_lora", "frames", eid)
        has_frames = os.path.isdir(fdir) and len(glob.glob(os.path.join(fdir, "step_*.jpg"))) >= 4
        return (
            int(has_frames) * 100
            + o4["autonomous_success"] * 60
            + (1 - o2["autonomous_success"]) * 20
            + (1 - o0["autonomous_success"]) * 10
            + min(o4["steps"], 40) * 0.5
            - o4["collisions"] * 2.0
        )
    return max(eps_list, key=score)


def plot_qualitative(eps_list, res_map):
    """Figure 3: Top-down trajectory comparison + 3 first-person O4 keyframes (start, discovery, autonomous STOP)."""
    ep = pick_showcase_episode(eps_list, res_map)
    eid = ep["episode_id"]
    cat = CAT_LABELS.get(ep["target_category"], ep["target_category"])

    sim = make_sim(ep["scene_id"], scene_dataset_cfg=ep["scene_dataset_cfg"], navmesh_path=ep["navmesh_path"], sim_gpu=-1)
    bounds = sim.pathfinder.get_bounds()
    lo, hi = bounds[0], bounds[1]
    # Sample top-down navmesh floor mask
    res_g = 220
    xs = np.linspace(lo[0], hi[0], res_g)
    zs = np.linspace(lo[2], hi[2], res_g)
    nav_img = np.zeros((res_g, res_g), dtype=np.float32)
    y_floor = ep["start_pos"][1]
    for iz, z in enumerate(zs):
        for ix, x in enumerate(xs):
            nav_img[iz, ix] = 1.0 if sim.pathfinder.is_navigable(np.array([x, y_floor, z], dtype=np.float32)) else 0.0
    sim.close()

    fig = plt.figure(figsize=(14.5, 4.9), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1.0, 1.0, 1.0], wspace=0.14)

    # Panel 1: Top-down trajectory map
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(nav_img, origin="lower", extent=[lo[0], hi[0], lo[2], hi[2]], cmap="Greys_r", alpha=0.28)
    for inst in ep["instances"]:
        mn, mx = inst["aabb_min"], inst["aabb_max"]
        rect = Rectangle((mn[0], mn[2]), mx[0] - mn[0], mx[2] - mn[2], facecolor="#ffdf00", edgecolor="#cc8800", linewidth=1.6, alpha=0.75, zorder=3)
        ax.add_patch(rect)
    # Dummy handle for target legend
    ax.plot([], [], marker="s", markersize=8, linestyle="None", color="#ffdf00", markeredgecolor="#cc8800", label=f"Target: {cat}")

    for g, ls, lw in [
        ("O0_frontier_geom", ":", 1.6),
        ("O2_3B_harness", "--", 1.8),
        ("O3_7B_harness", "-.", 1.9),
        ("O4_3B_harness_lora", "-", 2.6),
    ]:
        r = res_map[g][eid]
        tr = np.array(r["trajectory"])
        tag = f"{g.split('_')[0]} ({'OK' if r['autonomous_success'] else 'Fail'}, {r['steps']}st)"
        ax.plot(tr[:, 0], tr[:, 1], linestyle=ls, linewidth=lw, color=COLORS[g], label=tag, zorder=4)
        ax.scatter(tr[-1, 0], tr[-1, 1], color=COLORS[g], edgecolor="black", s=40, zorder=5)

    sp = ep["start_pos"]
    ax.scatter(sp[0], sp[2], marker="*", s=150, color="black", zorder=6, label="Start")
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.set_title(f"(a) Top-Down Trajectories\n({ep['scene_id']} | Target: {cat})", fontweight="bold", fontsize=10.5)
    ax.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.90)
    ax.set_aspect("equal", adjustable="datalim")

    # Panels 2-4: O4 first-person keyframes (Start, Mid/Discovery, Final STOP)
    fdir = os.path.join(OUT_V5, "eval", "O4_3B_harness_lora", "frames", eid)
    frames = sorted(glob.glob(os.path.join(fdir, "step_*.jpg")))
    if frames:
        idxs = [0, len(frames) // 2, len(frames) - 1]
        titles = [
            f"(b) O4 Start (Step 0)",
            f"(c) O4 Mid-Exploration (Step {idxs[1]})",
            f"(d) O4 Visual Autonomous STOP (Step {idxs[2]})",
        ]
        for k, (fi, ttl) in enumerate(zip(idxs, titles)):
            axk = fig.add_subplot(gs[0, k + 1])
            im = cv2.cvtColor(cv2.imread(frames[fi]), cv2.COLOR_BGR2RGB)
            axk.imshow(im)
            axk.set_title(ttl, fontweight="bold", fontsize=10)
            axk.axis("off")

    fig.suptitle(f"Qualitative Coordinate-Free ObjectNav Rollout on Unseen Apartment ({eid}: Target = {cat})", fontsize=12.5, fontweight="bold", y=0.99)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.12)
    out = os.path.join(FIG_DIR, "objectnav_qualitative_v5.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out, flush=True)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_mpl()

    summ = {g: json.load(open(os.path.join(OUT_V5, "eval", g, "summary.json"))) for g in GROUPS}
    res_map = {}
    all_res = {}
    for g in GROUPS:
        eps_r = json.load(open(os.path.join(OUT_V5, "eval", g, "episodes_results.json")))
        all_res[g] = eps_r
        res_map[g] = {r["episode_id"]: r for r in eps_r}

    test_meta = json.load(open(os.path.join(OUT_V5, "splits", "test_episodes_objectnav.json")))
    cats = test_meta["selected_categories"]
    dstats = json.load(open(os.path.join(OUT_V5, "data_stats_v5.json")))
    lmeta = json.load(open(os.path.join(OUT_V5, "lora_best_meta_v5.json")))
    mverify = json.load(open(os.path.join(OUT_V5, "merge_verify_v5.json")))
    cstats = json.load(open(os.path.join(OUT_V5, "category_stats.json")))

    # 1. objectnav_summary_v5.csv
    scols = [
        "Group", "N", "Autonomous_SR_pct", "Autonomous_SPL_pct",
        "Oracle_Stop_SR_pct", "Oracle_Stop_SPL_pct", "Soft_SPL_pct",
        "Mean_Final_DTG_m", "Collisions_per_ep", "Premature_Stop_pct",
        "Avg_Latency_s", "Peak_VRAM_GB", "Harness_Intervention_pct",
    ]
    with open(os.path.join(OUT_V5, "objectnav_summary_v5.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(scols)
        for g in GROUPS:
            s = summ[g]["overall"]
            w.writerow([
                g, s["num_episodes"], s["autonomous_sr_pct"], s["autonomous_spl_pct"],
                s["oracle_stop_sr_pct"], s["oracle_stop_spl_pct"], s["soft_spl_pct"],
                s["mean_final_dtg_m"], s["collisions_per_ep"], s["premature_stop_pct"],
                s["avg_latency_s"], s["peak_vram_gb"], s["harness_intervention_pct"],
            ])

    # 2. objectnav_by_category_v5.csv
    ccols = [
        "Category", "Group", "N", "Autonomous_SR_pct", "Autonomous_SPL_pct",
        "Oracle_Stop_SR_pct", "Soft_SPL_pct", "Mean_Final_DTG_m", "Collisions_per_ep",
    ]
    with open(os.path.join(OUT_V5, "objectnav_by_category_v5.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ccols)
        for c in cats:
            for g in GROUPS:
                s = summ[g]["by_category"][c]
                w.writerow([
                    c, g, s["num_episodes"], s["autonomous_sr_pct"], s["autonomous_spl_pct"],
                    s["oracle_stop_sr_pct"], s["soft_spl_pct"], s["mean_final_dtg_m"], s["collisions_per_ep"],
                ])

    # 3. objectnav_per_episode_v5.csv
    ecols = [
        "Group", "Episode_ID", "Scene_ID", "Target_Category", "Geo_Start_m", "Steps",
        "Autonomous_Success", "Autonomous_SPL", "Oracle_Stop_Success", "Oracle_Stop_SPL",
        "Soft_SPL", "Final_DTG_m", "Min_DTG_m", "Path_Length_m", "Collisions",
        "Premature_Stop", "VLM_Calls", "Mean_Step_Latency_s",
    ]
    with open(os.path.join(OUT_V5, "objectnav_per_episode_v5.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ecols)
        for g in GROUPS:
            for r in all_res[g]:
                w.writerow([
                    g, r["episode_id"], r["scene_id"], r["target_category"], r["geo_start"], r["steps"],
                    r["autonomous_success"], round(r["autonomous_spl"], 4),
                    r["oracle_stop_success"], round(r["oracle_stop_spl"], 4),
                    round(r["soft_spl"], 4), r["final_dtg"], r["min_dtg"], r["path_length"],
                    r["collisions"], r["premature_stop"], r["vlm_calls"], r["mean_step_latency_s"],
                ])

    # 4. Generate 3 300-DPI figures
    plot_metrics_overview(summ)
    plot_category_sr(summ, cats)
    plot_qualitative(test_meta["episodes"], res_map)

    # 5. report_v5_objectnav.md
    tr_d, va_d = dstats["train"], dstats["val"]
    lines = [
        "# v5 Coordinate-Free Semantic ObjectNav Report (ReplicaCAD Unseen Apartments)\n",
        "## 1. Task Protocol & Fairness Constraints",
        "- **Zero Goal Coordinates**: No agent receives GPS distance, goal bearing, or ground-truth map data. Inputs are strictly first-person RGB-D (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV), target category name, and self-odometry local memory (`LocalObstacleMemory` + 0.5m `FrontierMemory`).",
        "- **Zero-Leakage Scene Splits**: Reused exact `v4` disjoint ReplicaCAD splits (`seed=42`: `45` Train / `15` Val / `30` Unseen Test; empty pairwise intersections verified).",
        f"- **Selected Target Categories ({len(cats)})**: {', '.join(f'`{c}`' for c in cats)} — verified present across all 90 scenes.",
        f"- **Evaluation Set**: `60` fixed unseen episodes (`10` per category, `max_steps=80`, greedy decoding `do_sample=False`, Habitat ObjectNav 1.0m AABB exterior navigable viewpoint success region, no oracle arrival cues).\n",
        "## 2. Stage 2 Teacher Trajectory Collection & Data Composition",
        f"- **Train**: `7B+Harness` attempted `{tr_d['rollouts_7b_attempted']}` rollouts → `{tr_d['rollouts_7b_reached']}` reached target → **`{tr_d['rollouts_7b_kept_clean']}` clean 7B trajectories kept** (`{tr_d['pct_7b_trajectories']}%`). Supplemented with **`{tr_d['rollouts_shortest_path_added']}` ShortestPathFollower trajectories** (`{tr_d['pct_shortest_path_trajectories']}%`) projected onto the identical 6-action Harness+Frontier interface. Total: **`{tr_d['total_clean_trajectories']}` trajectories (`{tr_d['total_step_samples']}` step pairs: `{tr_d['steps_7b']}` from 7B, `{tr_d['steps_shortest_path']}` from ShortestPath)**.",
        f"- **Val**: `7B+Harness` kept `{va_d['rollouts_7b_kept_clean']}` clean trajectories (`{va_d['pct_7b_trajectories']}%`) + `{va_d['rollouts_shortest_path_added']}` ShortestPath (`{va_d['pct_shortest_path_trajectories']}%`) = **`{va_d['total_clean_trajectories']}` trajectories (`{va_d['total_step_samples']}` step pairs)**.\n",
        "## 3. Stage 3 LoRA Distillation & `merge_and_unload()` Verification",
        f"- **Best Val Checkpoint**: Epoch `{lmeta['epoch']}`, step `{lmeta['opt_step']}`, **`val_loss = {lmeta['val_loss']:.4f}`**, `val_acc = {lmeta['val_acc_pct']}%`, `val_stop_acc = {lmeta['val_stop_acc_pct']}%`, peak train VRAM `{lmeta['peak_train_vram_gb']} GB`.",
        f"- **Weight Merge Verification (`merge_and_unload()`)**: Checked `{mverify['num_steps_checked']}` validation frames — action agreement **`{mverify['agreement_count']}/{mverify['num_steps_checked']}` (`{mverify['agreement_pct']}%`)**, step latency reduced by **`{mverify['speedup_pct']}%`** (`{mverify['unmerged_latency_s']:.4f} s` → **`{mverify['merged_latency_s']:.4f} s`**), peak VRAM **`{mverify['merged_vram_gb']:.2f} GB`**.\n",
        "## 4. Main 5-Group ObjectNav Benchmark (60 Unseen Episodes, 300 Rollouts)\n",
        "| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GROUPS:
        s = summ[g]["overall"]
        lines.append(
            f"| `{g}` | **{s['autonomous_sr_pct']:.1f}%** | **{s['autonomous_spl_pct']:.1f}%** | "
            f"{s['oracle_stop_sr_pct']:.1f}% | {s['oracle_stop_spl_pct']:.1f}% | {s['soft_spl_pct']:.1f}% | "
            f"{s['mean_final_dtg_m']:.2f} | {s['collisions_per_ep']:.2f} | {s['premature_stop_pct']:.1f}% | "
            f"{s['avg_latency_s']:.3f} | {s['peak_vram_gb']:.2f} |"
        )

    lines += [
        "\n## 5. Per-Category Autonomous SR (%) Breakdown (10 Episodes per Category)\n",
        "| Category | " + " | ".join(f"`{g}`" for g in GROUPS) + " |",
        "|---|" + "|".join(["---:"] * len(GROUPS)) + "|",
    ]
    for c in cats:
        row = [f"**{CAT_LABELS.get(c, c)}**"]
        for g in GROUPS:
            row.append(f"{summ[g]['by_category'][c]['autonomous_sr_pct']:.1f}%")
        lines.append("| " + " | ".join(row) + " |")

    rep_path = os.path.join(OUT_V5, "report_v5_objectnav.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Generated CSVs, 3 figures, and", rep_path, flush=True)


if __name__ == "__main__":
    main()
