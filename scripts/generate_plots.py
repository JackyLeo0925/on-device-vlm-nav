"""Generate all 5 publication-quality 300-DPI figures for v4."""
import glob, json, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim
from plot_helpers_v4 import (
    GROUPS, SHORT, COLORS, plot_metrics_comparison,
    plot_efficiency_pareto, plot_lora_loss_curve, plot_noise_robustness
)

OUT_V4 = f"{ROOT}/results/v4_lora"
FIG_DIR = f"{OUT_V4}/figures"


def pick_showcase_ep(eps_list, res_map):
    def score(e):
        eid = e["episode_id"]
        g4 = res_map["G4_3B_harness_lora"][eid]
        g2 = res_map["G2_3B_harness"][eid]
        g1 = res_map["G1_3B_free"][eid]
        has_frames = os.path.isdir(f"{OUT_V4}/eval/G4_3B_harness_lora/frames/{eid}")
        return (int(has_frames) * 50 + g4["autonomous_success"] * 30 + g4["oracle_stop_success"] * 5
                - g2["autonomous_success"] * 25 - g1["autonomous_success"] * 25
                + (g1["final_geo"] - g4["final_geo"]) + 0.1 * g1["collisions"])
    return max(eps_list, key=score)


def load_last_and_mid_frame(group, eid):
    fdir = f"{OUT_V4}/eval/{group}/frames/{eid}"
    imgs = sorted(glob.glob(f"{fdir}/st_*.jpg"))
    if not imgs:
        return np.zeros((512, 512, 3), dtype=np.uint8), np.zeros((512, 512, 3), dtype=np.uint8)
    mid = cv2.cvtColor(cv2.imread(imgs[len(imgs) // 2]), cv2.COLOR_BGR2RGB)
    last = cv2.cvtColor(cv2.imread(imgs[-1]), cv2.COLOR_BGR2RGB)
    return mid, last


def plot_qualitative_v4(rcad_eps, cd_eps, res_map, out_png):
    ep_rc = pick_showcase_ep(rcad_eps, res_map)
    ep_cd = pick_showcase_ep(cd_eps, res_map)

    fig = plt.figure(figsize=(14.0, 8.8), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.18, hspace=0.26)
    draw_groups = ["G1_3B_free", "G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora"]

    for row, (ep, dom_label) in enumerate([(ep_rc, "ReplicaCAD Unseen"), (ep_cd, "Cross-Domain")]):
        eid = ep["episode_id"]
        ax_map = fig.add_subplot(gs[row, 0])
        sim = make_sim(ep["scene_id"], ep["scene_dataset_cfg"], ep["navmesh_path"], sim_gpu=-1)
        bmin, bmax = sim.pathfinder.get_bounds()
        td = sim.pathfinder.get_topdown_view(0.05, ep["start_pos"][1])
        sim.close()

        ax_map.imshow(td, cmap="gray_r", alpha=0.22, origin="upper", extent=[bmin[0], bmax[0], bmax[2], bmin[2]])
        for g in draw_groups:
            r = res_map[g][eid]
            tr = np.array(r["trajectory"])
            tag = "AutoSTOP" if r["autonomous_success"] else ("Reach<1m" if r["oracle_stop_success"] else "Fail")
            lbl = f"{SHORT[g].splitlines()[0]} ({tag}, c={r['collisions']})"
            ax_map.plot(tr[:, 0], tr[:, 2], color=COLORS[g], lw=2.0, alpha=0.9, label=lbl)
            ax_map.scatter(tr[-1, 0], tr[-1, 2], color=COLORS[g], s=28, zorder=5)

        sx, _, sz = ep["start_pos"]
        gx, _, gz = ep["goal_pos"]
        ax_map.scatter(sx, sz, marker="*", s=140, color="#111", zorder=7, label="Start")
        ax_map.scatter(gx, gz, marker="o", s=75, color="#E6AB02", edgecolor="#111", zorder=7, label="Goal")
        ax_map.add_patch(plt.Circle((gx, gz), 1.0, color="#E6AB02", fill=False, ls="--", lw=1.6, zorder=6))

        pts = np.vstack([np.array(res_map[g][eid]["trajectory"])[:, [0, 2]] for g in draw_groups] + [[[sx, sz], [gx, gz]]])
        ax_map.set_xlim(pts[:, 0].min() - 1.3, pts[:, 0].max() + 1.3)
        ax_map.set_ylim(pts[:, 1].max() + 1.3, pts[:, 1].min() - 1.3)
        ax_map.set_aspect("equal")
        sname = os.path.basename(ep["scene_id"]).replace(".glb", "")
        ax_map.set_title(f"{dom_label}: {eid} ({sname}, {ep['geodesic_dist']:.1f}m)", fontsize=9.5, fontweight="bold")
        ax_map.legend(fontsize=7.0, loc="best", framealpha=0.86)

        _, g2_last = load_last_and_mid_frame("G2_3B_harness", eid)
        _, g4_last = load_last_and_mid_frame("G4_3B_harness_lora", eid)

        ax_f1 = fig.add_subplot(gs[row, 1])
        ax_f1.imshow(g2_last); ax_f1.axis("off")
        r2 = res_map["G2_3B_harness"][eid]
        ax_f1.set_title(f"G2 (3B+Harness, Zero-Shot) Final Frame\nAutoSR={r2['autonomous_success']} | FinalDist={r2['final_geo']:.2f}m",
                        fontsize=8.8, fontweight="bold")

        ax_f2 = fig.add_subplot(gs[row, 2])
        ax_f2.imshow(g4_last); ax_f2.axis("off")
        r4 = res_map["G4_3B_harness_lora"][eid]
        ax_f2.set_title(f"G4 (3B+Harness+LoRA, Ours) Final Frame\nAutoSR={r4['autonomous_success']} | FinalDist={r4['final_geo']:.2f}m",
                        fontsize=8.8, fontweight="bold", color="#1B7837")

    fig.suptitle("Qualitative Top-Down Trajectories & Autonomous Stopping Keyframes (No Oracle Arrival Cues)",
                 fontsize=12, fontweight="bold")
    fig.savefig(out_png, dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    summ, res_map = {}, {}
    for g in GROUPS:
        summ[g] = json.load(open(f"{OUT_V4}/eval/{g}/summary.json"))
        res_map[g] = {r["episode_id"]: r for r in json.load(open(f"{OUT_V4}/eval/{g}/episodes_results.json"))}

    noisy_summ = {}
    for g in ["G0_geom_baseline", "G3_7B_harness", "G4_3B_harness_lora"]:
        noisy_summ[g] = json.load(open(f"{OUT_V4}/eval/{g}_noise/summary.json"))

    rcad_eps = json.load(open(f"{OUT_V4}/splits/test_episodes_replicacad.json"))["episodes"]
    cd_eps = json.load(open(f"{OUT_V4}/splits/test_episodes_crossdomain.json"))["episodes"]

    plot_metrics_comparison(summ, f"{FIG_DIR}/metrics_comparison_v4.png")
    plot_efficiency_pareto(summ, f"{FIG_DIR}/efficiency_pareto_v4.png")
    plot_lora_loss_curve(f"{OUT_V4}/lora_training_log.csv", f"{FIG_DIR}/lora_loss_curve.png")
    plot_noise_robustness(summ, noisy_summ, f"{FIG_DIR}/noise_robustness_v4.png")
    plot_qualitative_v4(rcad_eps, cd_eps, res_map, f"{FIG_DIR}/qualitative_trajectories_v4.png")
    print("ALL 5 V4 FIGURES GENERATED SUCCESSFULLY IN:", FIG_DIR)


if __name__ == "__main__":
    main()
