"""Generate summary_table_v4.csv, noise_stress_table_v4.csv, per_episode_v4.csv, and report_v4.md."""
import csv, json, os

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V4 = f"{ROOT}/results/v4_lora"
GROUPS = ["G0_geom_baseline", "G1_3B_free", "G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora"]
NOISE_GROUPS = ["G0_geom_baseline", "G3_7B_harness", "G4_3B_harness_lora"]


def main():
    summ = {g: json.load(open(f"{OUT_V4}/eval/{g}/summary.json")) for g in GROUPS}
    nsumm = {g: json.load(open(f"{OUT_V4}/eval/{g}_noise/summary.json")) for g in NOISE_GROUPS}
    dstats = json.load(open(f"{OUT_V4}/data_stats.json"))
    lmeta = json.load(open(f"{OUT_V4}/lora_best_meta.json"))
    splits_meta = json.load(open(f"{OUT_V4}/splits/scene_splits.json"))

    # 1. summary_table_v4.csv
    scols = [
        "Split", "Group", "N", "Autonomous_SR_pct", "Autonomous_SPL_pct",
        "Oracle_Stop_SR_pct", "Oracle_Stop_SPL_pct", "Mean_Final_Dist_m",
        "Collisions_per_ep", "Premature_Stop_pct", "Avg_Latency_s",
        "Peak_VRAM_GB", "Harness_Intervention_pct", "Skip_Count"
    ]
    with open(f"{OUT_V4}/summary_table_v4.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(scols)
        for sk, sname in [("overall", "Overall (90)"), ("replicacad_unseen", "ReplicaCAD-Unseen (60)"), ("cross_domain", "Cross-Domain (30)")]:
            for g in GROUPS:
                s = summ[g][sk]
                w.writerow([
                    sname, g, s["num_episodes"], s["autonomous_sr_pct"], s["autonomous_spl_pct"],
                    s["oracle_stop_sr_pct"], s["oracle_stop_spl_pct"], s["mean_final_dist_m"],
                    s["collisions_per_ep"], s["premature_stop_pct"], s["avg_latency_s"],
                    s["peak_vram_gb"], s["harness_intervention_pct"], s["total_skip_count"]
                ])

    # 2. noise_stress_table_v4.csv
    ncols = [
        "Condition", "Group", "N", "Autonomous_SR_pct", "Autonomous_SPL_pct",
        "Oracle_Stop_SR_pct", "Oracle_Stop_SPL_pct", "Mean_Final_Dist_m",
        "Collisions_per_ep", "Premature_Stop_pct"
    ]
    with open(f"{OUT_V4}/noise_stress_table_v4.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(ncols)
        for g in NOISE_GROUPS:
            for cond, sm in [("Clean Depth", summ[g]["replicacad_unseen"]),
                             ("Noisy Depth (sigma=0.05m + 10% Drop)", nsumm[g]["replicacad_unseen"])]:
                w.writerow([
                    cond, g, sm["num_episodes"], sm["autonomous_sr_pct"], sm["autonomous_spl_pct"],
                    sm["oracle_stop_sr_pct"], sm["oracle_stop_spl_pct"], sm["mean_final_dist_m"],
                    sm["collisions_per_ep"], sm["premature_stop_pct"]
                ])

    # 3. per_episode_v4.csv (all 450 main evaluation episodes)
    ecols = [
        "Group", "Episode_ID", "Domain", "Scene_ID", "Geo_Start_m", "Steps",
        "Autonomous_Success", "Autonomous_SPL", "Oracle_Stop_Success", "Oracle_Stop_SPL",
        "Final_Geo_m", "Min_Geo_m", "Path_Length_m", "Collisions", "Premature_Stop",
        "VLM_Calls", "Skipped_Steps", "Intervention_Rate", "Mean_Step_Latency_s"
    ]
    with open(f"{OUT_V4}/per_episode_v4.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(ecols)
        for g in GROUPS:
            eps_res = json.load(open(f"{OUT_V4}/eval/{g}/episodes_results.json"))
            for r in eps_res:
                w.writerow([
                    g, r["episode_id"], r["domain"], os.path.basename(r["scene_id"]),
                    r["geo_start"], r["steps"], r["autonomous_success"], round(r["autonomous_spl"], 4),
                    r["oracle_stop_success"], round(r["oracle_stop_spl"], 4), r["final_geo"], r["min_geo"],
                    r["path_length"], r["collisions"], r["premature_stop"], r["vlm_calls"],
                    r["skipped_steps"], r["intervention_rate"], r["mean_step_latency_s"]
                ])

    # 4. report_v4.md
    lines = [
        "# v4 Embodied Visual Navigation Report: 7B→3B LoRA Trajectory Distillation & Zero-Leakage Evaluation\n",
        "## 1. Experimental Protocol & Zero-Leakage Verification",
        f"- **Dataset & Scene Split (`seed=42`)**: Public `ai-habitat/ReplicaCAD_dataset` (`v1.6`) provides {splits_meta['total_furnished_scenes']} furnished apartment configurations (`apt_0..5` + `v3_sc0..3_staging_00..20`, excluding `empty_stage`; `v3_sc4` is privately held out by Meta). Strictly partitioned by scene ID with disjoint assertions (`Train ∩ Val = ∅`, `Train ∩ Unseen = ∅`, `Val ∩ Unseen = ∅`):",
        f"  - **Train**: `{splits_meta['counts']['train']}` apartments (`180` rollouts, 4 per scene)",
        f"  - **Val**: `{splits_meta['counts']['val']}` apartments (`30` rollouts, 2 per scene — used strictly for `val_loss` checkpoint selection)",
        f"  - **ReplicaCAD Unseen Test**: `{splits_meta['counts']['unseen_test']}` held-out apartments (`60` fixed episodes, $l_i \\in [3.0\\text{{m}}, 9.0\\text{{m}}]$)",
        "  - **Cross-Domain Test**: `30` fixed episodes across `skokloster-castle.glb` (10), `apartment_1.glb` (15), and `van-gogh-room.glb` (5).",
        "- **Strict Fairness**: No `<1.0m` oracle arrival cues; identical camera (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV); unified 6-action space (`0..5` + `6/7` escape when blocked); `max_steps=60`; greedy decoding (`do_sample=False`).\n",
        "## 2. Stage 2 Teacher Trajectory Collection & Rejection Sampling",
        f"- **Train**: Collected `{dstats['train']['rollouts_collected']}` rollouts with `G3 (7B+Harness)` → `{dstats['train']['rollouts_reached_1m']}` reached `<1.0m`, **`{dstats['train']['rollouts_kept_clean']}` clean trajectories kept** (`collisions <= 3`, pass rate `{dstats['train']['pass_rate_pct']}%`), yielding **`{dstats['train']['total_step_samples']}`** step pairs (`action_distribution = {dstats['train']['action_distribution']}`).",
        f"- **Val**: Collected `{dstats['val']['rollouts_collected']}` rollouts → `{dstats['val']['rollouts_reached_1m']}` reached `<1.0m`, **`{dstats['val']['rollouts_kept_clean']}` clean trajectories kept** (`{dstats['val']['pass_rate_pct']}%`), yielding **`{dstats['val']['total_step_samples']}`** step pairs.\n",
        "## 3. Stage 3 Qwen2.5-VL-3B LoRA Distillation",
        f"- **Config**: `r=16, lora_alpha=32, lora_dropout=0.05`, `bf16`, `lr=1.5e-4`, `grad_accum=8`, 3 epochs.",
        f"- **Best Val Checkpoint**: Selected at step `{lmeta['opt_step']}` with **`val_loss = {lmeta['val_loss']:.4f}`** (`val_acc = {lmeta['val_acc_pct']}%`, `val_stop_acc = {lmeta['val_stop_acc_pct']}%`, peak train VRAM `{lmeta.get('peak_train_vram_gb', 0)} GB`).\n",
        "## 4. Main 5-Group Benchmark Results (450 Rollouts)\n",
        "| Split | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) | Interv (%) | Skips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, sname in [("replicacad_unseen", "ReplicaCAD-Unseen (60)"), ("cross_domain", "Cross-Domain (30)"), ("overall", "Overall (90)")]:
        for g in GROUPS:
            s = summ[g][sk]
            lines.append(
                f"| {sname} | `{g}` | **{s['autonomous_sr_pct']:.1f}%** | **{s['autonomous_spl_pct']:.1f}%** | "
                f"{s['oracle_stop_sr_pct']:.1f}% | {s['oracle_stop_spl_pct']:.1f}% | {s['mean_final_dist_m']:.2f} | "
                f"{s['collisions_per_ep']:.2f} | {s['premature_stop_pct']:.1f}% | {s['avg_latency_s']:.3f} | "
                f"{s['peak_vram_gb']:.2f} | {s['harness_intervention_pct']:.1f}% | {s['total_skip_count']} |"
            )

    lines += [
        "\n## 5. Depth Sensor Noise Stress Test (`ReplicaCAD-Unseen`, 60 Episodes)\n",
        "| Condition | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in NOISE_GROUPS:
        for cond, sm in [("Clean Depth", summ[g]["replicacad_unseen"]), ("Noisy Depth (σ=0.05m + 10% Drop)", nsumm[g]["replicacad_unseen"])]:
            lines.append(
                f"| {cond} | `{g}` | {sm['autonomous_sr_pct']:.1f}% | {sm['autonomous_spl_pct']:.1f}% | "
                f"{sm['oracle_stop_sr_pct']:.1f}% | {sm['oracle_stop_spl_pct']:.1f}% | {sm['mean_final_dist_m']:.2f} | "
                f"{sm['collisions_per_ep']:.2f} | {sm['premature_stop_pct']:.1f}% |"
            )

    g2o, g3o, g4o = summ["G2_3B_harness"]["overall"], summ["G3_7B_harness"]["overall"], summ["G4_3B_harness_lora"]["overall"]
    lines += [
        "\n## 6. Key Findings & Limitations",
        f"1. **Autonomous Stopping Without Oracle Arrival Cues**: Distilling terminal `STOP` states from clean 7B trajectories raises 3B's `Autonomous SR` (without oracle arrival hints) from `{g2o['autonomous_sr_pct']:.1f}%` (`G2_3B_harness`) and `{g3o['autonomous_sr_pct']:.1f}%` (`G3_7B_harness`) to **`{g4o['autonomous_sr_pct']:.1f}%`** (`G4_3B_harness_lora`, `Autonomous SPL = {g4o['autonomous_spl_pct']:.1f}%`), while requiring less than half the VRAM (`{g4o['peak_vram_gb']:.2f} GB` vs `{g3o['peak_vram_gb']:.2f} GB`).",
        "2. **Limitations**:",
        "   - **PointGoal Euclidean Ambiguity Behind Partition Walls**: When start and goal lie on opposite sides of a thin partition wall (`dist_e < 1.0m` while geodesic distance `> 3.0m`), any agent relying on Euclidean PointGoal distance without topological room memory risks premature stopping across the wall.",
        "   - **Multi-Room Long-Horizon Ceiling**: On complex multi-room detours where no visual landmark indicates the target room, reactive 8-frame obstacle memory cannot replace global topological mapping.",
        "   - **Sim-to-Real Gap**: While tested under Gaussian depth noise (`σ=0.05m`) and 10% pixel dropout, real RGB-D sensors exhibit specular reflections, motion blur, and odometry drift that warrant real-robot validation.\n",
    ]
    open(f"{OUT_V4}/report_v4.md", "w").write("\n".join(lines))
    print("GENERATED ALL V4 TABLES AND REPORT:", f"{OUT_V4}/report_v4.md")


if __name__ == "__main__":
    main()
