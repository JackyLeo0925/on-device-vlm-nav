# Failure-Distribution-Aware Online Preference Optimization for Calibrated Stopping in Compact / Single-GPU (7 GB) VLM ObjectNav

![Python](https://img.shields.io/badge/Python-3.9-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-bf16%20%2B%20PEFT-ee4c2c.svg)
![Habitat-Sim](https://img.shields.io/badge/Simulator-Habitat--Sim-2ca02c.svg)
![Backbone](https://img.shields.io/badge/VLM-Qwen2.5--VL--3B-6f42c1.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A closed-loop indoor visual navigation framework in **Habitat-Sim** built around a **sensor-grounded discrete-action VLM agent** (`Qwen2.5-VL-3B`, `7.08 GB` single-GPU VRAM) under a **Privileged-Training, Sensor-Only-Deployment** paradigm. During training, simulator navmesh counterfactuals (`ShortestPathFollower`) mine closed-loop failure preference pairs; at deployment, the merged 3B policy operates strictly from first-person RGB-D and ego-odometry (`LocalObstacleMemory` + `0.5m` `FrontierMemory`) with **zero goal coordinates, zero map priors, and zero oracle arrival cues**.

> **Core Finding — Bidirectional Stopping Collapse**: Standard online DPO without distribution-aware safeguards suffers two symmetric failure modes on discrete-action stopping: (1) **Over-Stopping Collapse** without Cumulative Failure Replay (`6.00%` Auto SR, `93.33%` premature stop across 5 seeds), and (2) **Under-Stopping Drift** without **Chosen-Action NLL regularization** (`59.33%` Auto SR despite `84.67%` Oracle SR, because pure DPO suppresses both chosen and rejected action likelihoods). Combining **Cumulative Failure Replay** + **Chosen-Action NLL regularization** calibrates the `STOP` decision boundary and transfers strictly zero-shot to real 3D-scanned HM3D-v2 homes.

---

## Method Overview

```mermaid
flowchart LR
    subgraph Train["Privileged Training (ReplicaCAD, Closed-Loop)"]
        A["Rollout Policy (Qwen2.5-VL-3B)"] --> B["Navmesh Counterfactuals (ShortestPathFollower)"]
        B --> C["Failure Mining (FP_STOP / FN_STOP / COLL)"]
        C --> D["Cumulative Failure Replay (R1 FP Anchors + R2)"]
        D --> E["Online Step-DPO + Chosen-Action NLL (λ=0.10)"]
        E --> A
    end
    subgraph Deploy["Sensor-Only Deployment (Zero-Shot HM3D-v2, 7.08 GB VRAM)"]
        F["1st-Person RGB-D + Ego-Odometry"] --> G["LocalObstacleMemory + 0.5m FrontierMemory"]
        G --> H["Merged 3B Policy (6.49 FPS, Zero Map Priors)"]
        H --> I["Calibrated Discrete Action (FWD / TURN / STOP)"]
    end
    E -.->|"Merge LoRA Weights"| H
```

---

## Headline Summary

| Benchmark & Setting | Key Metric (Ours: `O7`/`H7`, 3B Merged) | Key Baselines & Statistical Evidence | Single-GPU Footprint |
|---|---|---|---|
| **ReplicaCAD Unseen ObjectNav** (`N=60`, **5 Seeds**, `30` unseen apartments) | **`73.00 ± 6.71%`** Auto SR, **`49.04 ± 4.31%`** Auto SPL, `10.33 ± 1.83%` PremStop | vs. w/o Chosen-Action NLL (`59.33 ± 6.41%`, paired `t = 7.09, p = 0.0021`); vs. w/o Replay (`6.00 ± 2.53%`, paired `t = 27.47, p = 1.0e-5`) | **`7.08 GB` Peak VRAM** |
| **Stratified HM3D-v2 500-Episode Validation Subset** (**all 36 val houses**, `max_steps=250`, dual-threshold `0.10m` / `0.35m`) | **`45.60%`** SR @ `0.35m` (36-house CI **`[40.43, 50.69]`**), **`14.80%`** SR @ `0.10m` (Habitat-Lab default `VIEW_POINTS`), **`48.80%`** Open-Vocab (`bed`/`toilet`) | vs. SFT `H4` (`26.20%` @ `0.35m`, **30W/4T/2L**, `p_holm = 6.05e-14`; `5.20%` @ `0.10m`, `p = 2.77e-7`); vs. Offline DPO `H5` (`21.00%` @ `0.35m`, **34W/1T/1L**, `p_holm = 3.73e-22`; `5.40%` @ `0.10m`, `p = 1.43e-7`) | **`6.49 FPS`** (`0.154 s/step`, single RTX 4090) |
| **HM3D-v2 5-Seed Cross-Dataset Generalization** (`N=120`, `35` houses, **5 Seeds**) | **`47.83 ± 3.15%`** SR @ `0.35m`, **`15.67 ± 1.09%`** SR @ `0.10m`, **`50.50 ± 6.94%`** Open-Vocab, **`49.60 ± 3.58%`** Cross-Floor | Low cross-seed variance across all 5 seeds (`{42, 123, 2026, 7, 999}`) with zero HM3D fine-tuning | Single-GPU merged 3B (`7.08 GB`) |
| **HM3D-v2 External Baselines Head-to-Head** (`N=120`, `35` houses, unified `250`-step protocol) | **`48.33%`** SR @ `0.35m` (`15.83%` @ `0.10m`), `18.75%` SPL | vs. **`VLFM*`** (`22.50%` @ `0.35m`, `p_holm = 2.25e-5`; `7.50%` @ `0.10m`, `p = 0.0525`; `1.43×` faster); vs. `Frontier-OWLv2` (`10.83%`); vs. `VLMnav-7B` (`7.50%`, `15.57 GB`) | Clear Auto SR lead & faster inference vs. `VLFM*` (comparable SPL; trails `VLFM*` on Soft-SPL) |

---

## Part 1: Bidirectional Stopping Collapse & Mechanism Proof (`v10` + `v11` + `v13`)

### 1.1 Exact `P(STOP | x)` Decision Boundary & Reliability Diagram (`v10` + `v13`, 720 Distance-Stratified States)

Probing exact next-token `P(STOP | x)` across 720 fixed states stratified into 6 geodesic distance bins (`[0, 0.35m]` true-stop through `>6.0m` far-field) reveals the exact mechanism behind both failure modes:

| Model | `P(STOP)` `[0, 0.35m]` | `P(STOP)` `> 2.0m` | ECE ↓ | Brier ↓ | Rollout-60 Precision / Recall / **F1 (%)** |
|---|---:|---:|---:|---:|---:|
| `O4_sft_v5` (SFT) | 0.4511 | 0.0055 | 0.1010 | 0.1105 | 46.34 / 90.48 / 61.29 |
| `O5_offline_dpo` (Offline DPO) | 0.4468 | 0.0030 | 0.1137 | 0.1147 | 61.36 / 90.00 / 72.97 |
| `O6_online_dpo_r1` (Online R1) | 0.2650 | 0.0698 | **0.0605** | 0.1083 | 80.95 / 87.18 / 83.95 |
| **`O7_online_dpo_r2` (Ours: Replay + NLL)** | **0.2370** | 0.0735 | 0.0638 | 0.1119 | **85.71 / 89.36 / 87.50** |
| `O7a_r2_noreplay` (*Over-Stop Collapse*) | 0.5039 | **0.1695** | 0.0828 | 0.1039 | 22.41 / 92.86 / **36.11** |
| `A1_no_nll` (*Under-Stop Drift*, `λ_NLL = 0`) | **0.1411** | 0.0360 | 0.1135 | 0.1294 | 93.94 / **59.62** / 72.94 |

![STOP Probability vs Geodesic Distance](assets/figures/v10_stop_prob_vs_distance.png)
![STOP Reliability Diagram](assets/figures/v10_stop_reliability_diagram.png)

### 1.2 5-Seed Systemic Collapse Verification (`v11`, Seeds `{42, 123, 2026, 7, 999}`)

| Arm | Seed 42 | Seed 123 | Seed 2026 | Seed 7 | Seed 999 | **Mean ± Std Auto SR (%)** | **Auto SPL (%)** | **Oracle SR (%)** | **PremStop (%)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`O7_Full` (Ours: Replay + Chosen-Action NLL)** | 70.00 | 70.00 | 65.00 | 80.00 | 80.00 | **`73.00 ± 6.71`** | **`49.04 ± 4.31`** | 80.00 ± 5.27 | 10.33 ± 1.83 |
| `A1_NoNLL` (`λ_NLL = 0`, Under-Stop) | 51.67 | 60.00 | 55.00 | 68.33 | 61.67 | `59.33 ± 6.41` | `35.26 ± 5.01` | **84.67 ± 2.74** | 2.67 ± 1.90 |
| `O7a_NoReplay` (R2-only, Over-Stop) | 3.33 | 3.33 | 6.67 | 8.33 | 8.33 | **`6.00 ± 2.53`** | `5.34 ± 1.86` | 7.67 ± 2.53 | **93.33 ± 3.54** |

- Paired across 5 seeds: `O7_Full vs O7a_NoReplay` (`t = 27.47, p = 1.0e-5`); `O7_Full vs A1_NoNLL` (`t = 7.09, p = 0.0021`).

![5-Seed Systemic Collapse](assets/figures/v11_5seed_systemic_collapse.png)

### 1.3 Mechanism Ablations: Online SFT (DAgger), Replay Strategy, Chosen-Action NLL vs. Reference-KL, and Pure-Inference Harness Ablation (`v11` + `v13`)

**A. Online Step-DPO vs. Online SFT (DAgger) on Identical Rollouts (`v11`, Seed 42)**

| Group | Method | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | PremStop (%) |
|---|---|---:|---:|---:|---:|
| **`O7_online_dpo_r2`** | **Online Step-DPO + Cumulative Failure Replay + NLL (Ours)** | **70.00** | 45.77 | **78.33** | **11.67** |
| `S1_online_sft_cum` | Online SFT (DAgger) on `R1 ∪ R2` (`y_chosen` only) | 61.67 | **46.36** | 66.67 | 21.67 |
| `S2_online_sft_r2_noreplay` | Online SFT (DAgger) on R2-only (no replay) | 25.00 | 17.88 | 26.67 | 70.00 |
| `O7a_matched_steps` | Online Step-DPO on R2-only (no replay, matched `lr=1.5e-5`) | 3.33 | 3.33 | 5.00 | 96.67 |

**B. Replay Strategy Ablation (270 Matched Pairs, `v11`)**

| Group | Replay Composition | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | PremStop (%) |
|---|---|---:|---:|---:|---:|
| **`O7_cum_failure_replay`** | **Cumulative Failure Replay (Ours: R2 + R1 `FP_STOP` anchors)** | **70.00** | **45.77** | **78.33** | **11.67** |
| `R4_balanced_replay` | 1:1:1 Class-Balanced Replay (`90 FP / 90 FN / 90 COLL`) | 61.67 | 41.87 | 66.67 | 18.33 |
| `R2_fp_only_replay` | R2 + 47 R1 `FP_STOP` Pairs Only | 53.33 | 40.21 | 58.33 | 36.67 |
| `R1_random_replay` | R2 + 47 Random Offline Pairs (Non-Failure Replay) | 50.00 | 39.21 | 55.00 | 31.67 |
| `O7a_no_replay_matched` | No Replay (R2-only) | 3.33 | 3.33 | 5.00 | 96.67 |
| `R3_fn_only_replay` | R2 + 33 R1 `FN_STOP` Pairs Only (Zero `FP_STOP` Replay) | **0.00** | 0.00 | 0.00 | **100.00** |

**C. Chosen-Action NLL Post-Hoc Sensitivity Sweep vs. Reference-KL Regularization (`v11`)**

> *Hyperparameter Protocol Note*: `λ_NLL = 0.10` (`O7`) was the pre-fixed default hyperparameter chosen in `v6` and kept frozen across all ReplicaCAD and HM3D-v2 evaluations (`v6`–`v13`). The `λ_NLL ∈ {0.00, 0.01, 0.05, 0.20, 0.50}` sweep below is a post-hoc sensitivity analysis on ReplicaCAD (`N=60`), not used for test-set selection.

| Group | Regularizer | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Final DTG (m) | PremStop (%) |
|---|---|---:|---:|---:|---:|---:|
| `A1_nll_0.00` | Pure DPO (`λ_NLL = 0.00`) | 51.67 | 28.11 | **86.67** | 2.625 | 3.33 |
| `N1_nll_0.01` | Chosen-Action NLL (`λ_NLL = 0.01`) | 56.67 | 37.92 | 71.67 | 2.660 | 10.00 |
| `N2_nll_0.05` | Chosen-Action NLL (`λ_NLL = 0.05`) | 55.00 | 37.28 | 70.00 | 2.295 | 15.00 |
| **`O7_nll_0.10`** | **Chosen-Action NLL (`λ_NLL = 0.10`, Pre-fixed Default)** | **70.00** | **45.77** | 78.33 | 1.623 | 11.67 |
| `N3_nll_0.20` | Chosen-Action NLL (`λ_NLL = 0.20`, post-hoc) | **80.00** | 51.21 | 81.67 | 1.171 | 10.00 |
| `N4_nll_0.50` | Chosen-Action NLL (`λ_NLL = 0.50`, post-hoc) | 78.33 | **53.29** | 83.33 | **1.156** | 11.67 |
| `K1_ref_kl_0.10` | Reference-KL Regularization (`λ_KL = 0.10`, no NLL) | 63.33 | 41.74 | 75.00 | 2.306 | 8.33 |

![v11 Mechanism Ablations](assets/figures/v11_mechanism_ablations.png)

**D. Pure-Inference Harness Component Ablation (`v13`, ReplicaCAD 60 Unseen, `O7` Seed 42, Zero Retraining)**

| Arm | Auto SR @ `0.35m` (%) | Auto SPL @ `0.35m` (%) | Auto SR @ `0.10m` (%) | Oracle SR (%) | PremStop (%) | Collisions/ep |
|---|---:|---:|---:|---:|---:|---:|
| **`O7_Full (v6)`** | **70.00** | **45.77** | 25.00 | 78.33 | 11.67 | 11.28 |
| `O7_wo_frontier` (w/o `FrontierMemory`) | 70.00 | 45.57 | **35.00** | 78.33 | **3.33** | 14.47 |
| `O7_wo_antiloop` (w/o `OdomAntiLoop`) | **71.67** | **46.34** | 26.67 | **80.00** | 10.00 | **10.58** |
| `O7_wo_both` (w/o Frontier & Anti-loop) | 70.00 | 45.67 | 33.33 | 78.33 | **3.33** | 14.12 |

- Disabling `FrontierMemory`, `OdomAntiLoop`, or **both** at inference time leaves Auto SR completely intact (`70.00%–71.67%`), confirming that navigation and calibrated stopping are genuinely internalized in the 3B policy weights rather than driven by hand-engineered exploration heuristics (`FrontierMemory` primarily lowers mean collisions from `14.12–14.47` to `11.28/ep`).

![ObjectNav Qualitative Rollouts](assets/figures/objectnav_qualitative_v5.png)

---

## Part 2: Zero-Shot Real-World HM3D-v2 Scaling (Stratified 500-Episode Subset / 36 Houses), 5-Seed Generalization & External Baselines (`v9` + `v12` + `v13`)

All ReplicaCAD-trained models (`H4`, `H5`, `H7`) are evaluated **strictly zero-shot** on real 3D-scanned **HM3D-v2 validation houses** (`max_steps=250`, natural `"TV"` prompt for `tv_monitor`, greedy decoding `do_sample=False`). Because Habitat-Lab's default `VIEW_POINTS` success threshold is **`dtg <= 0.10m`** whereas our discrete `0.50m`-step agent was evaluated at **`dtg <= 0.35m`** (half-step tolerance), we report **both thresholds side-by-side** across all models (`results/dual_threshold_audit.json`).

### 2.1 Stratified 500-Episode HM3D-v2 Validation Subset Across All 36 Houses (`v12` + `v13`)

| Subset (N / Houses) | `H4` SFT SR @ `0.35m` (%) | `H5` Offline DPO SR @ `0.35m` (%) | **`H7` (Ours) SR @ `0.35m` (%)** | **36-House Cluster 95% CI** | **`H7` SPL @ `0.35m` (%)** | **`H7` SR @ `0.10m` (%)** | **`H7 vs H4` W/T/L (`p_holm`)** | **`H7 vs H5` W/T/L (`p_holm`)** |
|---|---:|---:|---:|---|---:|---:|---|---|
| **Overall (500 / 36)** | 26.20 | 21.00 | **45.60** | **`[40.43, 50.69]`** | **17.24** | **14.80** *(vs 5.20 / 5.40)* | **30/4/2** (`6.05e-14`) | **34/1/1** (`3.73e-22`) |
| In-Taxonomy 4 (334 / 36) | 28.14 | 22.75 | **44.01** | `[37.58, 50.86]` | **15.99** | — | 27/7/2 (`1.47e-06`) | 31/4/1 (`1.25e-11`) |
| **Open-Vocab 2: `bed`/`toilet` (166 / 33)** | 22.29 | 17.47 | **48.80** | **`[41.36, 55.88]`** | **19.74** | — | 23/7/3 (`4.20e-08`) | 27/3/3 (`1.43e-10`) |
| Same-Floor (396 / 36) | 27.53 | 22.47 | **47.22** | `[41.54, 52.96]` | **18.56** | — | 29/4/3 (`2.29e-10`) | 32/2/2 (`2.34e-16`) |
| **Cross-Floor (104 / 24)** | 21.15 | 15.38 | **39.42** | `[28.16, 51.69]` | **12.19** | — | **14/10/0** (`5.46e-04`) | **17/7/0** (`3.25e-06`) |

- **Dual-Threshold & House-Level Robustness**: At `dtg <= 0.35m`, paired 36-house Wilcoxon signed-rank test yields `p_holm = 4.66e-9` (`H7 vs H4`, `Δ = +19.40 pp [15.05, 23.48]`) and `p_holm = 1.16e-9` (`H7 vs H5`, `Δ = +24.60 pp [20.25, 28.63]`); Leave-One-House-Out (LOHO) SR stays in `[44.31%, 46.60%]`. At Habitat-Lab's default **`dtg <= 0.10m`** threshold, `H7` achieves **`14.80%`** Auto SR (`5.29%` SPL) vs. `H4`'s `5.20%` (`+9.60 pp`, McNemar `68/20`, `p = 2.77e-7`) and `H5`'s `5.40%` (`+9.40 pp`, McNemar `64/17`, `p = 1.43e-7`).

![HM3D-v2 500-Episode Scaling and 36-House Robustness](assets/figures/v12_hm3d_500_scaling.png)

### 2.2 5-Seed Zero-Shot Cross-Dataset Generalization on HM3D-120 (`v13`, 35 Houses, 250 Steps, Zero Retraining)

Evaluating all 5 ReplicaCAD-trained `O7` seeds (`{42, 123, 2026, 7, 999}`) zero-shot on `hm3d_test_120.json`:

| Seed | SR @ `0.35m` (%) | SPL @ `0.35m` (%) | SR @ `0.10m` (%) | SPL @ `0.10m` (%) | Oracle SR @ `0.35m` (%) | Open-Vocab (`bed`/`toilet`) @ `0.35m` (%) | Cross-Floor @ `0.35m` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `42` | 48.33 | 18.75 | 15.83 | 5.47 | 58.33 | 47.50 | 44.00 |
| `123` | 45.83 | 21.47 | 15.00 | 7.30 | 55.83 | 42.50 | 52.00 |
| `2026` | 44.17 | 15.89 | 17.50 | 6.24 | 57.50 | 47.50 | 48.00 |
| `7` | 52.50 | 18.49 | 15.00 | 5.65 | 62.50 | 55.00 | 52.00 |
| `999` | 48.33 | 18.37 | 15.00 | 5.79 | 60.83 | 60.00 | 52.00 |
| **Mean ± Std** | **`47.83 ± 3.15`** | **`18.59 ± 1.98`** | **`15.67 ± 1.09`** | **`6.09 ± 0.73`** | **`59.00 ± 2.66`** | **`50.50 ± 6.94`** | **`49.60 ± 3.58`** |

### 2.3 Head-to-Head External Baselines & `VLFM*` Fairness Audit (`v9` + `v12` + `v13`, `N=120`, 35 Houses, Unified 250-Step Protocol)

| Method | Paradigm | SR @ `0.35m` (%) | 35-House 95% CI | SR @ `0.10m` (%) | SPL @ `0.35m` (%) | Soft-SPL (%) | Clean Latency (s/step) | FPS | Peak VRAM (GB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `VLMnav-7B` (`B1`) | Zero-shot 7B VLM | 7.50 | `[2.70, 12.90]` | 1.67 | 3.42 | 13.08 | 0.1442 | 6.94 | 15.57 |
| `Frontier-OWLv2` (`B2`) | Modular 2D Frontier + OWLv2 | 10.83 | `[5.50, 16.70]` | 1.67 | 7.10 | 13.74 | **0.0725** | **13.80** | **0.92** |
| `VLFM*` (`0.35m` stop, `v13`) | Adapted VLFM (`stop_radius=0.35m`) | 19.17 | — | 5.83 | 13.31 | 24.24 | 0.2199 | 4.55 | 4.22 |
| **`VLFM*` (`0.90m` stop, `v12`)** | **Adapted VLFM (BLIP-2 + GroundingDINO + MobileSAM + 2D Map)** | 22.50 | `[14.08, 30.83]` | 7.50 | 16.57 | **27.72** | 0.2199 | 4.55 | 4.22 |
| `H4` (SFT, 3B) | Sensor-grounded VLM + SFT | 23.33 | `[16.50, 30.60]` | 3.33 | 11.24 | 19.62 | 0.1440 | 6.94 | 7.08 |
| `H5` (Offline DPO, 3B) | Sensor-grounded VLM + Offline DPO | 23.33 | `[17.00, 29.60]` | 4.17 | 10.14 | 18.07 | 0.1563 | 6.40 | 7.08 |
| **`H7` (Ours, 3B Merged)** | **Online Step-DPO R2 + Replay + Chosen-Action NLL** | **48.33** | **`[39.80, 56.60]`** | **15.83** | **18.75** | 20.69 | 0.1541 | 6.49 | 7.08 |

> **`VLFM*` Protocol & Fairness Note**: `VLFM*` is adapted under our unified 250-step protocol in an isolated `vlfm` conda environment (official `ObstacleMap` / `ValueMap` / `ObjectPointCloudMap` / `AcyclicEnforcer` + `Salesforce/blip2-itm-vit-g (fp16)` + `IDEA-Research/grounding-dino-base` + `MobileSAM (vit_t)`, distinct from VLFM's native 500-step / PointNav-policy protocol). To verify that `VLFM*`'s `75.0%` premature stop was not an artifact of `POINTNAV_STOP_RADIUS=0.90m`, we ran a fairness control (`v13`) with `POINTNAV_STOP_RADIUS=0.35m`: Auto SR *dropped* to `19.17%` (`5.83%` @ `0.10m`) while PremStop remained `70.0%` (`104/120` stops triggered by `object_radius` at mean `final_dtg = 4.92m`), confirming open-vocabulary GroundingDINO false positives—not stop radius—as the primary bottleneck. Compared against the stronger `VLFM* (0.90m)`, `H7` achieves a clear **Auto SR advantage** (`+25.83 pp` @ `0.35m`, `p_holm = 2.25e-5`; `+8.33 pp` @ `0.10m`, `p = 0.0525`) and **1.43× faster inference** (`6.49` vs. `4.55 FPS`), while Auto SPL is comparable (`18.75%` vs. `16.57%`, 95% CI `[-5.54, +9.50]`) and Soft-SPL trails `VLFM*` (`20.69%` vs. `27.72%`).

![External SOTA Pareto Frontier](assets/figures/v12_external_sota_pareto.png)

---

## Part 3: PointGoal & Depth-Noise Robustness (`v4`)

We also validate the underlying physical-visual harness and `7B → 3B` distillation on **90 fixed PointGoal episodes** (`60` ReplicaCAD Unseen + `30` Cross-Domain) and a **60-episode depth-sensor noise stress test** (`σ = 0.05m` Gaussian + `10%` pixel dropout):

| Condition (N=60) | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Coll/ep | PremStop (%) |
|---|---|---:|---:|---:|---:|---:|
| Clean Depth | `G0_geom_baseline` | 85.0 | 79.2 | 85.0 | 5.80 | 3.3 |
| Noisy Depth (`σ = 0.05m` + 10% drop) | `G0_geom_baseline` | 76.7 | 71.0 | 76.7 | 1.68 | 1.7 |
| Clean Depth | `G4_3B_harness_lora` | **78.3** | 58.4 | 78.3 | 10.07 | 0.0 |
| Noisy Depth (`σ = 0.05m` + 10% drop) | `G4_3B_harness_lora` | **78.3** | 52.9 | 78.3 | **1.10** | 0.0 |

![Depth Noise Robustness](assets/figures/noise_robustness_v4.png)
![Qualitative PointGoal Trajectories](assets/figures/qualitative_trajectories_v4.png)

---

## Repository Structure

```text
on-device-vlm-nav/
├── assets/figures/                      # 24 publication-grade 300-DPI figures (v4–v13)
│   ├── v12_hm3d_500_scaling.png
│   ├── v12_external_sota_pareto.png
│   ├── v11_mechanism_ablations.png
│   ├── v11_5seed_systemic_collapse.png
│   ├── v10_stop_prob_vs_distance.png
│   ├── v10_stop_reliability_diagram.png
│   ├── v10_stop_calibration_prf.png
│   ├── v10_round_transition.png
│   ├── v9_external_baselines_hm3d.png
│   ├── v9_pareto_vram_latency.png
│   ├── v8_hm3d_horizon_and_tv_fix.png
│   ├── v8_ablation_and_multiseed.png
│   ├── hm3d_transfer_comparison_v7.png
│   ├── hm3d_category_sr_v7.png
│   ├── v6_iterative_progression.png
│   ├── v6_category_gain.png
│   ├── objectnav_metrics_v5.png
│   ├── objectnav_category_sr_v5.png
│   ├── objectnav_qualitative_v5.png
│   ├── metrics_comparison_v4.png
│   ├── efficiency_pareto_v4.png
│   ├── lora_loss_curve.png
│   ├── noise_robustness_v4.png
│   └── qualitative_trajectories_v4.png
├── configs/
│   ├── scene_splits.json                # Strict 45 Train / 15 Val / 30 Unseen Test ReplicaCAD split
│   └── v4_config.yaml
├── results/                             # All summary/category/per-episode CSVs, stats JSONs & reports (v4–v13)
│   ├── dual_threshold_audit.json        # v13: 0.10m vs 0.35m dual-threshold offline audit
│   ├── v13_vlfm_strict_stop.csv         # v13: VLFM* 0.90m vs 0.35m stopping-radius fairness check
│   ├── v13_harness_ablation.csv         # v13: Pure-inference Harness component ablation
│   ├── v13_hm3d120_5seed.csv            # v13: 5-seed zero-shot HM3D-120 generalization
│   ├── report_v13.md
│   ├── hm3d_500_summary.csv
│   ├── hm3d_500_by_category.csv
│   ├── hm3d_500_per_episode.csv
│   ├── hm3d_500_stats.csv
│   ├── vlfm_clean_latency.json
│   ├── v12_vlfm_comparison.csv
│   ├── v12_vlfm_stats.csv
│   ├── report_v12.md
│   ├── report_v11_ablations.md
│   ├── report_v10_mechanism.md
│   ├── report_v9.md
│   └── ...                              # v4–v11 CSVs, JSONs & markdown reports (all files < 5 MB)
├── scripts/                             # End-to-end training, evaluation, ablation & plotting scripts (v4–v12)
├── src/                                 # Simulator wrapper, sensor-grounded harness, frontier memory & VLM agent
│   ├── __init__.py
│   ├── env_wrapper.py
│   ├── frontier_memory.py
│   ├── geom_baseline.py
│   ├── harness.py
│   ├── metrics.py
│   ├── objectnav_env.py
│   └── vlm_agent.py
├── tests/
│   └── test_core_invariants.py          # Core unit tests (geometry, parser, DPO logprob boundary, zero-leakage)
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quickstart & Minimal Smoke Test

**Tested Environment**: Python `3.9`, `torch 2.6.0+cu124`, `transformers 4.57.6`, `peft 0.17.1`, `habitat-sim 0.3.3` (headless CPU rendering `gpu_device_id=-1`). All scripts resolve paths relative to the repository root (overridable via `NAV_PROJECT_ROOT`).

```bash
# 1. Minimal Smoke Test (no GPU or datasets required; verifies geometry, parser, DPO boundary & zero-leakage)
python tests/test_core_invariants.py
python -m py_compile src/*.py scripts/*.py tests/*.py

# 2. v10/v11 Mechanism Probes, 5-Seed Suite & Ablations
python scripts/compute_house_stats_v10.py
python scripts/make_v10_report_and_plots.py
python scripts/prepare_v11_data_and_audit.py
python scripts/make_v11_report_and_plots.py

# 3. v12 Part A: Stratified HM3D-v2 500-Episode All-36-House Evaluation & Scaling Plots
python scripts/make_hm3d_splits_v12_500.py
for g in H4_sft_v5_500 H5_offline_dpo_500 H7_online_dpo_r2_500; do
  python scripts/run_chunked_v8.py scripts/evaluate_hm3d_v12_500.py --group $g --gpu 0 --max_steps 250 --max_scenes 2
done
python scripts/make_v12_part_a_stats_and_plots.py

# 4. v12 Part B: Isolated VLFM* Reproduction (in dedicated `vlfm` conda env) & Pareto Report
# conda activate vlfm
python scripts/setup_vlfm_weights.py
python scripts/evaluate_vlfm_v12.py --smoke 3 --gpu 0
python scripts/evaluate_vlfm_v12.py --latency_bench --gpu 0
python scripts/run_chunked_v8.py scripts/evaluate_vlfm_v12.py --gpu 0 --max_steps 250 --max_scenes 1
# conda activate nav
python scripts/make_v12_part_b_vlfm_and_report.py
```

---

## Limitations

- **Discrete Action Granularity vs. `0.10m` Viewpoint Threshold**: Our discrete `0.50m` forward step naturally causes a drop from `45.60%` (`dtg <= 0.35m`) to `14.80%` (`dtg <= 0.10m`, Habitat-Lab default `VIEW_POINTS`) on HM3D-500, though `H7` still outperforms SFT (`5.20%`) and Offline DPO (`5.40%`) by `~2.8×` (`p <= 2.77e-7`). Adding a fine-grained final approach action (`0.15m` micro-step) should directly close this gap.
- **Privileged Simulator Counterfactuals During Training**: While deployment and evaluation are strictly sensor-only (`Privileged-Training, Sensor-Only-Deployment`), training-stage failure mining uses simulator `ShortestPathFollower` counterfactuals rather than unsupervised real-robot self-supervision.
- **Residual Stopping Gap on Cluttered / Small Objects & Real-Scan Collisions**: On HM3D-500, `H7` reaches `60.40%` Oracle SR vs. `45.60%` Autonomous SR (`24.35` collisions/ep under deterministic greedy decoding); multi-view close-range stop verification, lightweight deadlock escape, and physical robot deployment remain future work.
