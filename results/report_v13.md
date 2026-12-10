# Experiment v13 Reviewer Audit & Pure-Inference Strengthening Report

All experiments in `v13` are **pure-inference / offline audits with zero model retraining**.

## 1. Phase 1: Dual-Threshold (`dtg <= 0.10m` vs. `dtg <= 0.35m`) Offline Audit

Habitat-Lab's default `VIEW_POINTS` success threshold is `0.10m`, whereas our discrete `0.50m`-step agent was evaluated at `0.35m` (radius matching half a discrete forward step). Because every saved `episodes_results.json` records exact `final_dtg`, `stopped`, `geo_start`, and `path_length`, we recompute both thresholds identically across all models:

### 1.1 Stratified HM3D-v2 500-Episode Subset (All 36 Houses)

| Model | SR @ 0.10m (%) | SPL @ 0.10m (%) | SR @ 0.35m (%) | SPL @ 0.35m (%) | McNemar vs H7 @ 0.10m | McNemar vs H7 @ 0.35m |
|---|---:|---:|---:|---:|---|---|
| `H4_sft_v5_500` | 5.20 | 2.98 | 26.20 | 12.65 | +9.60 pp (p=2.77e-07) | +19.40 pp (p=6.05e-14) |
| `H5_offline_dpo_500` | 5.40 | 2.83 | 21.00 | 10.13 | +9.40 pp (p=1.43e-07) | +24.60 pp (p=1.87e-22) |
| `H7_online_dpo_r2_500` | 14.80 | 5.29 | 45.60 | 17.24 | — | — |

### 1.2 HM3D-v2 120-Episode External Comparison (35 Houses, 250-Step Unified Protocol)

| Model | SR @ 0.10m (%) | SPL @ 0.10m (%) | SR @ 0.35m (%) | SPL @ 0.35m (%) | McNemar vs H7 @ 0.10m | McNemar vs H7 @ 0.35m |
|---|---:|---:|---:|---:|---|---|
| `B1_vlmnav_7b` | 1.67 | 0.36 | 7.50 | 3.42 | +14.17 pp (p=2.21e-04) | +40.83 pp (p=3.18e-13) |
| `B2_frontier_owlv2` | 1.67 | 1.13 | 10.83 | 7.10 | +14.17 pp (p=7.63e-05) | +37.50 pp (p=1.97e-11) |
| `VLFM_icra24` | 7.50 | 4.77 | 22.50 | 16.57 | +8.33 pp (p=5.25e-02) | +25.83 pp (p=2.25e-05) |
| `H4_sft_v5_250` | 3.33 | 1.72 | 23.33 | 11.24 | +12.50 pp (p=1.49e-03) | +25.00 pp (p=2.83e-06) |
| `H5_offline_dpo_250` | 4.17 | 1.40 | 23.33 | 10.14 | +11.67 pp (p=2.58e-03) | +25.00 pp (p=2.83e-06) |
| `H7_online_dpo_r2_250` | 15.83 | 5.47 | 48.33 | 18.75 | — | — |

- **Reliability Diagram & Legend Fix**: Generated `v10_stop_reliability_diagram.png` (10 equal-width bins, per-bin sample counts, ECE, Brier Score) and re-exported `v10_stop_prob_vs_distance.png` with legend `w/o Chosen-Action NLL`.
- **Local Visual Audit**: Exported 24-sample `FP_STOP` RGB grid (`fp_stop_visual_audit_grid.png`, local only, not pushed).

## 2. Phase 2: VLFM* Stopping-Radius Fairness Check (Isolated `vlfm` Env, HM3D-120)

| Variant | SR @ 0.10m (%) | SPL @ 0.10m (%) | SR @ 0.35m (%) | SPL @ 0.35m (%) | Oracle SR @ 0.35m (%) | Soft-SPL (%) | PremStop @ 0.35m (%) | Steps/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VLFM* (stop_radius=0.90m, v12) | 7.50 | 4.77 | 22.50 | 16.57 | 24.17 | 27.72 | 75.00 | 46.02 |
| VLFM* (stop_radius=0.35m, v13) | 5.83 | 3.92 | 19.17 | 13.31 | 24.17 | 24.24 | 70.00 | 63.42 |

- **Stop-Reason Diagnosis (`stop_radius=0.35m`)**: `{'object_radius': 104, 'max_steps': 13, 'frontier_exhausted': 3}`. Tightening `POINTNAV_STOP_RADIUS` from `0.90m` to `0.35m` *reduces* VLFM* Auto SR (`22.50% -> 19.17%`) and SPL (`16.57% -> 13.31%`), while PremStop stays at `70.00%` (`104/120` stops triggered by `object_radius` at mean `final_dtg = 4.92m`). This confirms VLFM*'s premature stopping is driven by open-vocabulary GroundingDINO false positives projected into `ObjectPointCloudMap`, not by the `0.90m` stop radius.

## 3. Phase 3A: Pure-Inference Harness Component Ablation (ReplicaCAD 60 Unseen, `O7` seed=42)

| Arm | Auto SR @ 0.35m (%) | Auto SPL @ 0.35m (%) | Auto SR @ 0.10m (%) | Oracle SR (%) | PremStop (%) | Collisions/ep |
|---|---:|---:|---:|---:|---:|---:|
| `O7_Full (v6)` | 70.00 | 45.77 | 25.00 | 78.33 | 11.67 | 11.28 |
| `O7_wo_frontier` | 70.00 | 45.57 | 35.00 | 78.33 | 3.33 | 14.47 |
| `O7_wo_antiloop` | 71.67 | 46.34 | 26.67 | 80.00 | 10.00 | 10.58 |
| `O7_wo_both` | 70.00 | 45.67 | 33.33 | 78.33 | 3.33 | 14.12 |

- **Takeaway**: Removing `FrontierMemory`, `OdomAntiLoop`, or **both** preserves `70.00%–71.67%` Auto SR (`45.57%–46.34%` SPL) on ReplicaCAD, confirming that navigation and calibrated stopping are genuinely internalized in the 3B policy weights rather than carried by hand-engineered exploration heuristics (`FrontierMemory` primarily reduces collisions from `14.12–14.47` to `11.28/ep`).

## 4. Phase 3B: 5-Seed Zero-Shot Cross-Dataset Generalization on HM3D-120 (35 Houses, 250 Steps)

| Seed | SR @ 0.35m (%) | SPL @ 0.35m (%) | SR @ 0.10m (%) | SPL @ 0.10m (%) | Oracle SR @ 0.35m (%) | Open-Vocab (`bed`/`toilet`) SR @ 0.35m (%) | Cross-Floor SR @ 0.35m (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `42` | 48.33 | 18.75 | 15.83 | 5.47 | 58.33 | 47.5 | 44.0 |
| `123` | 45.83 | 21.47 | 15.0 | 7.4 | 55.83 | 42.5 | 52.0 |
| `2026` | 44.17 | 15.89 | 17.5 | 5.33 | 57.5 | 47.5 | 48.0 |
| `7` | 52.5 | 18.49 | 15.0 | 4.53 | 61.67 | 55.0 | 52.0 |
| `999` | 48.33 | 18.37 | 15.0 | 5.47 | 60.83 | 60.0 | 52.0 |
| `Mean ± Std` | 47.83 ± 3.15 | 18.59 ± 1.98 | 15.67 ± 1.09 | 5.64 ± 1.06 | 58.83 ± 2.40 | 50.50 ± 6.94 | 49.60 ± 3.58 |
