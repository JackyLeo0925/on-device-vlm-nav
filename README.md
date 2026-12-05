# On-Device VLM Embodied Navigation: Sensor-Grounded Harness & Failure-Targeted Iterative Online Step-DPO

![Python](https://img.shields.io/badge/Python-3.9-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-bf16%20%2B%20PEFT-ee4c2c.svg)
![Habitat-Sim](https://img.shields.io/badge/Simulator-Habitat--Sim-2ca02c.svg)
![Backbone](https://img.shields.io/badge/VLM-Qwen2.5--VL--3B%20%2F%207B-6f42c1.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A closed-loop indoor visual navigation framework in **Habitat-Sim** evaluating on-device **Qwen2.5-VL-3B** policies under strict scene-disjoint ReplicaCAD splits (`45` Train / `15` Val / `30` Unseen Test) and autonomous stopping without oracle arrival cues. Combining a sensor-grounded physical-visual harness (`LocalObstacleMemory` + 0.5m ego-odometry `FrontierMemory`) with **Failure-Targeted Iterative Online Step-DPO and Cumulative Failure Replay**, a merged **3B** policy (`7.09 GB` VRAM) improves **coordinate-free Semantic ObjectNav Autonomous SR** on 60 unseen episodes from **`0.0%` (zero-shot 3B/7B) → `31.7%` (SFT) → `70.0%` (Iterative Online Step-DPO R2)**, outperforming pure geometric frontier exploration (`15.0%`) by **`+55.0 pp`** and matched-budget offline DPO (`45.0%`) by **`+25.0 pp`**.

![v6 Iterative Online Step-DPO Progression](assets/figures/v6_iterative_progression.png)

## Headline Takeaways
- **Breaking the Zero-Coordinate Bottleneck on a 3B Budget**: When GPS/PointGoal coordinates are removed, pure geometric frontier exploration drops from `81.1%` (PointGoal) to `15.0%` (ObjectNav), and zero-shot VLMs (`3B` and `7B`) stall at `0.0%` Autonomous SR. Two rounds of Failure-Targeted Iterative Online Step-DPO raise a merged 3B model (`7.09 GB` VRAM) to **`70.0%` Autonomous SR** (`45.8%` Auto SPL, `78.3%` Oracle SR, `50.3%` Soft-SPL) while cutting premature stopping from `36.7%` to **`11.7%`**.
- **Online Failure Mining vs. Matched Offline DPO**: Under an identical `228`-pair preference budget, offline DPO on random teacher-state negatives (`O5_offline_dpo`) reaches `45.0%` Auto SR (`10.0%` on `TV Stand`), whereas closed-loop online mining of real policy failures (`FP_STOP`, `FN_STOP`, `COLL_DETOUR`) pushes `O6` to `56.7%` and `O7` to **`70.0%`** (`TV Stand`: **`10.0% → 70.0%`**, `Chair`/`Table`: **`30.0% → 90.0%`**).
- **Cumulative Failure Replay Prevents Boundary Oscillation**: Because Round 1 slashes `FP_STOP` (`47 → 21`) while exposing `FN_STOP` (`33 → 98`), training Round 2 without Round-1 `FP_STOP` anchors (`O7a_r2_noreplay`) causes severe stopping-boundary forgetting (`Premature Stop = 75.0%`, `Auto SR = 21.7%`). Retaining cumulative `R1 ∪ R2` failure anchors (`O7_online_dpo_r2`) eliminates oscillation and delivers an additional **`+13.3 pp`** gain.
- **Single-GPU Training & Merged Deployment**: Pre-computing reference log-probabilities allows DPO training on a single GPU at **`8.09 GB` peak VRAM**, and merging adapters via `merge_and_unload()` eliminates PEFT runtime overhead (`0.102–0.144 s/step` at `7.09–7.28 GB` VRAM — `53.3%` less memory than 7B's `15.59 GB`).

---

## Part 1: Coordinate-Free Semantic ObjectNav (`v5` + `v6`)

### Protocol & Fairness Constraints
- **Zero Goal Coordinates & No Oracle Arrival Cues**: No model receives goal distance, goal bearing, or ground-truth map information. Inputs are strictly first-person RGB-D (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV), target category name, and pure self-odometry local memory (`src/harness.py` + `src/frontier_memory.py`).
- **Scene-Disjoint Benchmark (`60` Fixed Unseen Episodes)**: Reuses the exact `seed=42` ReplicaCAD apartment split (`45` Train / `15` Val / `30` Unseen Test; `0` scene overlap verified across all Train/Val SFT and Online DPO preference files). Evaluates 6 furniture categories (`10` episodes/category, `DTG ∈ [3.58m, 11.40m]`, `max_steps=80`, greedy decoding `do_sample=False`, Habitat 1.0m 3D AABB exterior navigable viewpoint success region).
- **Stage 2 & Online Mining Transparency**: `v5` SFT (`O4`) uses `150` clean Train trajectories (`51` from `7B+Harness` [`34.0%`] + `99` `ShortestPathFollower` [`66.0%`] projected onto the same 6-action visual harness). `v6` mines closed-loop failures on Train (`180` rollouts/round): Round 1 (`228` pairs: `47 FP_STOP`, `33 FN_STOP`, `148 COLL_DETOUR`); Round 2 (`273` fresh pairs: `21 FP_STOP`, `98 FN_STOP`, `154 COLL_DETOUR`, aggregated with Round-1 `FP_STOP` anchors into `270` replay pairs).

### 9-Group Unseen ObjectNav Benchmark (60 Fixed Episodes)

| Group | Method | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O0_frontier_geom` | Geometric frontier baseline (no VLM) | 15.0 | 8.8 | 21.7 | 16.9 | 14.5 | 5.21 | **2.23** | 85.0 | 0.002 | 0.00 |
| `O1_3B_free` | Zero-shot 3B (no harness) | 0.0 | 0.0 | 8.3 | 7.4 | 9.9 | 5.46 | 76.90 | 0.0 | 0.145 | 7.07 |
| `O2_3B_harness` | Zero-shot 3B + Harness + Frontier | 0.0 | 0.0 | 70.0 | 33.8 | 6.7 | 3.87 | 17.87 | 0.0 | 0.144 | 7.09 |
| `O3_7B_harness` | Zero-shot 7B + Harness + Frontier | 0.0 | 0.0 | 35.0 | 24.0 | 11.6 | 4.63 | 13.52 | 1.7 | 0.178 | 15.59 |
| `O4_sft_v5` | 3B + Harness + SFT LoRA (merged) | 31.7 | 20.2 | 35.0 | 24.1 | 43.9 | 2.71 | 9.07 | 36.7 | **0.123** | 7.28 |
| `O5_offline_dpo` | Matched offline DPO control (merged) | 45.0 | 29.4 | 50.0 | 34.6 | 44.5 | 2.44 | 7.70 | 28.3 | 0.172* | 7.09 |
| `O6_online_dpo_r1` | Online Step-DPO Round 1 (merged) | 56.7 | 35.9 | 65.0 | 46.7 | 39.8 | 2.85 | 18.10 | 13.3 | 0.172* | 7.09 |
| `O7a_r2_noreplay` | *Ablation: R2 without replay (merged)* | 21.7 | 17.6 | 23.3 | 19.2 | 46.6 | 2.72 | 3.97 | 75.0 | 0.173* | 7.09 |
| **`O7_online_dpo_r2`** | **Online Step-DPO R2 + Replay (merged)** | **70.0** | **45.8** | **78.3** | **60.4** | **50.3** | **1.62** | 11.28 | **11.7** | 0.144* | **7.09** |

> *Latency & VRAM Note*: All fine-tuned models (`O4`–`O7`) are evaluated after `merge_and_unload()`. `O5`–`O7` were evaluated in 6-scene subprocess chunks (with concurrent dual-GPU training/evaluation during `O5`/`O6`), introducing periodic CUDA warmup and CPU rendering contention compared to single-process `O4` (`0.123 s/step`). `O7` achieves a median of **`1` collision/episode** (`20/60` zero-collision episodes), while `10/60` long-tail corner-deadlock episodes account for `87%` of mean collisions (`11.28/ep`).

### Per-Category Autonomous SR (%) Across 6 Furniture Classes (10 Episodes / Class)

| Category | `O0` Geom | `O1`–`O3` Zero-Shot | `O4` SFT | `O5` Offline DPO | `O6` Online R1 | **`O7` Online R2** |
|---|---:|---:|---:|---:|---:|---:|
| **Sofa** | 10.0 | 0.0 | 50.0 | 60.0 | 50.0 | **60.0** |
| **Chair** | 20.0 | 0.0 | 30.0 | 60.0 | 70.0 | **90.0** |
| **Table** | 20.0 | 0.0 | 30.0 | 40.0 | 80.0 | **90.0** |
| **TV Stand** | 0.0 | 0.0 | 10.0 | 10.0 | 50.0 | **70.0** |
| **Potted Plant** | 20.0 | 0.0 | 30.0 | 30.0 | 50.0 | **50.0** |
| **Refrigerator** | 20.0 | 0.0 | 40.0 | **70.0** | 40.0 | 60.0 |

![Per-Category ObjectNav Gain](assets/figures/v6_category_gain.png)
![ObjectNav Qualitative Rollout](assets/figures/objectnav_qualitative_v5.png)

---

## Part 2: PointGoal Navigation & Depth-Noise Robustness (`v4`)

We also benchmark the underlying physical-visual harness and `7B → 3B` LoRA trajectory distillation on **90 fixed PointGoal episodes** (`60` ReplicaCAD Unseen + `30` Cross-Domain across `Skokloster Castle`, `Apartment 1`, and `Van Gogh Room`, `450` rollouts total) without oracle arrival hints.

### Overall 5-Group PointGoal Results (90 Fixed Episodes)

| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G0_geom_baseline` | **81.1** | **72.2** | 81.1 | 72.2 | 2.01 | 3.89 | 5.6 | 0.001 | 0.00 |
| `G1_3B_free` | 0.0 | 0.0 | 34.4 | 21.1 | 5.69 | 32.23 | 14.4 | 0.118 | 7.07 |
| `G2_3B_harness` | 5.6 | 2.5 | 30.0 | 18.1 | 5.16 | 4.94 | 53.3 | 0.120 | 7.08 |
| `G3_7B_harness` | 0.0 | 0.0 | 77.8 | 52.5 | 4.57 | 9.29 | 0.0 | 0.155 | 15.59 |
| `G4_3B_harness_lora` | **76.7** | **55.8** | 76.7 | 55.8 | 2.41 | 7.61 | 2.2 | 0.157* | 7.27 |

> *Merged Latency*: Table reports dynamic unmerged PEFT (`0.157 s/step`). On a controlled 10-episode benchmark (`rcad_test_000..009`), `merge_and_unload()` reduces latency by **36.4%** to **`0.102 s/step`** (`7.28 GB` VRAM, `98.18%` step-level agreement).

### Depth Sensor Noise Stress Test (`σ = 0.05m` Gaussian + `10%` Dropout, N=60)

| Condition | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Coll/ep | Premature Stop (%) |
|---|---|---:|---:|---:|---:|---:|
| Clean Depth | `G0_geom_baseline` | 85.0 | 79.2 | 85.0 | 5.80 | 3.3 |
| Noisy Depth | `G0_geom_baseline` | 76.7 | 71.0 | 76.7 | 1.68 | 1.7 |
| Clean Depth | `G3_7B_harness` | 0.0 | 0.0 | 81.7 | 10.28 | 0.0 |
| Noisy Depth | `G3_7B_harness` | 0.0 | 0.0 | 76.7 | 2.13 | 0.0 |
| Clean Depth | `G4_3B_harness_lora` | **78.3** | 58.4 | 78.3 | 10.07 | 0.0 |
| Noisy Depth | `G4_3B_harness_lora` | **78.3** | 52.9 | 78.3 | 1.10 | 0.0 |

> *Why collisions drop under depth noise (`10.07 → 1.10/ep`)*: Both clean and noisy runs execute the same `evaluate_v4.py` collision-counting path. Because `LocalObstacleMemory` queries the *minimum* clearance inside each `0.36m` corridor, zero-mean Gaussian noise induces a one-sided conservative bias (`~0.10–0.15m` clearance margin inflation), raising Harness intervention (`69.8% → 75.9%`) and breaking deterministic greedy corner-rubbing deadlocks (`≥10`-collision episodes in `G4` drop from `13/60` to `1/60`).

![PointGoal Metrics Comparison](assets/figures/metrics_comparison_v4.png)
![Depth Noise Robustness](assets/figures/noise_robustness_v4.png)
![PointGoal Qualitative Trajectories](assets/figures/qualitative_trajectories_v4.png)

---

## Repository Structure

```text
on-device-vlm-nav/
├── assets/figures/                      # 300-DPI figures for ObjectNav (v5/v6) and PointGoal (v4)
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
├── configs/                             # Experiment config & scene_splits.json (45/15/30)
├── results/                             # CSV tables, training/mining logs & full markdown reports (v4/v5/v6)
├── scripts/                             # End-to-end reproduction scripts (PointGoal v4, ObjectNav v5, Online DPO v6)
├── src/                                 # Simulator wrapper, physical harness, frontier memory, VLM & metrics
│   ├── env_wrapper.py
│   ├── harness.py
│   ├── frontier_memory.py
│   ├── objectnav_env.py
│   ├── geom_baseline.py
│   ├── vlm_agent.py
│   └── metrics.py
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quickstart & Reproduction

All scripts resolve paths relative to the repository root (overridable via `NAV_PROJECT_ROOT`), expecting datasets under `./data` and pretrained HuggingFace checkpoints (`Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`) under `./models`.

```bash
# 1. Data & zero-leakage scene splits (ReplicaCAD v1.6)
python scripts/download_data.py
python scripts/make_splits.py

# 2. Coordinate-Free Semantic ObjectNav SFT baseline (v5)
python scripts/make_objectnav_splits.py
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 0 --num_shards 2 --gpu 0
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 1 --num_shards 2 --gpu 1
python scripts/collect_objectnav_teacher.py --mode finalize --num_shards 2
python scripts/train_lora_objectnav.py --epochs 3 --lr 1.5e-4 --oversample_stop 3 --gpu 0
for g in O0_frontier_geom O1_3B_free O2_3B_harness O3_7B_harness O4_3B_harness_lora; do
  python scripts/evaluate_objectnav.py --group $g --gpu 0
done

# 3. Failure-Targeted Iterative Online Step-DPO + Cumulative Failure Replay (v6)
python scripts/export_merged_v5.py
python scripts/mine_online_failures_v6.py --mode mine --round 1 --model_dir ./results/v6_online_dpo/models/sft_v5_merged --split train --shard 0 --num_shards 1 --gpu 0
python scripts/mine_online_failures_v6.py --mode mine --round 1 --model_dir ./results/v6_online_dpo/models/sft_v5_merged --split val --shard 0 --num_shards 1 --gpu 0
python scripts/mine_online_failures_v6.py --mode finalize --round 1 --num_shards 1
python scripts/train_dpo_v6.py \
  --ref_model_dir ./results/v6_online_dpo/models/sft_v5_merged \
  --train_jsonl ./results/v6_online_dpo/r1_train_dpo.jsonl \
  --val_jsonl ./results/v6_online_dpo/r1_val_dpo.jsonl \
  --ckpt_lora_dir ./results/v6_online_dpo/checkpoints/lora_o6_r1 \
  --out_merged_dir ./results/v6_online_dpo/models/o6_online_dpo_r1_merged \
  --log_csv ./results/v6_online_dpo/dpo_log_r1.csv \
  --meta_json ./results/v6_online_dpo/meta_o6_r1.json --epochs 2 --lr 3e-5 --beta 0.1 --nll_coef 0.1
# Repeat mining from o6_online_dpo_r1_merged for Round 2, aggregate R1 U R2 replay buffer, train O7, and evaluate:
for g in O5_offline_dpo O6_online_dpo_r1 O7_online_dpo_r2; do
  python scripts/run_chunked_v6.py scripts/evaluate_v6_dpo.py --group $g --gpu 0 --max_scenes 6
done
python scripts/make_v6_report_and_plots.py
```

---

## Limitations & Ongoing Work
- **Synthetic Single-Domain Asset Bias (ReplicaCAD → HM3D-v2)**: While ReplicaCAD provides clean scene-disjoint furnished apartments, its synthetic CAD furniture shares consistent textures and single-floor layouts; evaluating zero-shot transfer and multi-floor exploration on real-world 3D scans (**HM3D-v2**) is the primary next step.
- **Privileged Simulator Counterfactuals During Training**: Although deployment and evaluation are strictly coordinate-free and first-person only, training-stage counterfactual preference pairs (`ShortestPathFollower`) rely on simulator navmesh access during offline/online mining rather than unsupervised real-robot self-supervision.
- **Long-Tail Narrow-Corner Deadlocks & Close-Range Visual Ambiguity**: `10/60` narrow-furniture deadlock episodes account for `87%` of `O7`'s mean collisions (`median = 1`, `mean = 11.28`), and `3/4` remaining `FN_STOP` misses occur on close-range plain white refrigerator doors under `-15°` pitch; adding lightweight stochastic deadlock escape and multi-view close-range verification remains future work.
