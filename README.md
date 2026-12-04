# On-Device VLM Embodied Navigation: Sensor-Grounded Harness & 7B→3B LoRA Trajectory Distillation

Closed-loop indoor visual navigation framework in **Habitat-Sim** evaluating **Qwen2.5-VL-3B / 7B** under scene-disjoint splits, a unified 6-action space, and autonomous stopping without oracle arrival cues.

![Metrics Comparison](assets/figures/metrics_comparison_v4.png)

## Highlights
- **Scene-Disjoint Benchmark (90 Fixed Test Episodes)**: Partitioned Meta's `ReplicaCAD` furnished apartments by scene ID (`seed=42`: `45` Train / `15` Val / `30` Unseen Test = `60` unseen episodes) plus `30` Cross-Domain episodes (`Skokloster Castle`, `Apartment 1`, `Van Gogh Room`).
- **Autonomous Stopping via Trajectory Distillation**: Filtering `7B+Harness` teacher rollouts (`146/180` kept, `2271` step pairs) and supervising terminal `<1.0m` `STOP` transitions raises `3B+Harness+LoRA` (`G4`) **Autonomous SR from `5.6%` to `76.7%`** (`Autonomous SPL = 55.8%`) without oracle arrival cues.
- **On-Device Memory Footprint**: `G4` (`Qwen2.5-VL-3B + Harness + LoRA`) uses **`7.27 GB` VRAM** vs. `15.59 GB` for the `7B` teacher (`53.4%` memory reduction) at `0.157 s/step` (`0.102 s/step` after merging LoRA weights).

## Architecture Overview
1. **Physical-Visual Harness (`src/harness.py`)**: Projects `-15°` pitched RGB-D frames (`1.15m` height) into an 8-frame ego-centric obstacle memory, filters `0.36m`-wide corridors along 5 fixed directional slots (`1=L40°, 2=L20°, 3=0°, 4=R20°, 5=R40°`), renders `6/7` (`±60°`) visual escape cues when all forward slots are blocked, and applies self-odometry anti-loop masking plus open-corridor adaptive VLM skipping.
2. **7B→3B LoRA Trajectory Distillation (`scripts/collect_teacher_data.py`, `scripts/train_lora.py`)**: Collects `G3 (7B+Harness)` rollouts strictly on Train/Val scenes, discards trajectories with `>3` collisions, labels the first `<1.0m` geodesic state as `0 (STOP)`, and fine-tunes `Qwen2.5-VL-3B` via PEFT LoRA (`r=16, alpha=32`, best `val_loss = 0.1747`).

## Main 5-Group Benchmark Results (450 Evaluation Rollouts)

| Split | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReplicaCAD-Unseen (60) | `G0_geom_baseline` | **85.0** | **79.2** | 85.0 | 79.2 | 1.57 | 5.80 | 3.3 | 0.001 | 0.00 |
| ReplicaCAD-Unseen (60) | `G1_3B_free` | **0.0** | **0.0** | 31.7 | 20.3 | 5.93 | 41.98 | 11.7 | 0.118 | 7.07 |
| ReplicaCAD-Unseen (60) | `G2_3B_harness` | **8.3** | **3.8** | 30.0 | 19.3 | 5.17 | 5.37 | 63.3 | 0.119 | 7.08 |
| ReplicaCAD-Unseen (60) | `G3_7B_harness` | **0.0** | **0.0** | 81.7 | 57.7 | 4.46 | 10.28 | 0.0 | 0.155 | 15.59 |
| ReplicaCAD-Unseen (60) | `G4_3B_harness_lora` | **78.3** | **58.4** | 78.3 | 58.4 | 2.41 | 10.07 | 0.0 | 0.158 | 7.27 |
| Cross-Domain (30) | `G0_geom_baseline` | **73.3** | **58.3** | 73.3 | 58.3 | 2.90 | 0.07 | 10.0 | 0.001 | 0.00 |
| Cross-Domain (30) | `G1_3B_free` | **0.0** | **0.0** | 40.0 | 22.6 | 5.21 | 12.73 | 20.0 | 0.118 | 7.07 |
| Cross-Domain (30) | `G2_3B_harness` | **0.0** | **0.0** | 30.0 | 15.7 | 5.14 | 4.10 | 33.3 | 0.122 | 7.08 |
| Cross-Domain (30) | `G3_7B_harness` | **0.0** | **0.0** | 70.0 | 42.1 | 4.79 | 7.30 | 0.0 | 0.155 | 15.59 |
| Cross-Domain (30) | `G4_3B_harness_lora` | **73.3** | **50.5** | 73.3 | 50.5 | 2.40 | 2.70 | 6.7 | 0.156 | 7.27 |
| Overall (90) | `G0_geom_baseline` | **81.1** | **72.2** | 81.1 | 72.2 | 2.01 | 3.89 | 5.6 | 0.001 | 0.00 |
| Overall (90) | `G1_3B_free` | **0.0** | **0.0** | 34.4 | 21.1 | 5.69 | 32.23 | 14.4 | 0.118 | 7.07 |
| Overall (90) | `G2_3B_harness` | **5.6** | **2.5** | 30.0 | 18.1 | 5.16 | 4.94 | 53.3 | 0.120 | 7.08 |
| Overall (90) | `G3_7B_harness` | **0.0** | **0.0** | 77.8 | 52.5 | 4.57 | 9.29 | 0.0 | 0.155 | 15.59 |
| Overall (90) | `G4_3B_harness_lora` | **76.7** | **55.8** | 76.7 | 55.8 | 2.41 | 7.61 | 2.2 | 0.157 | 7.27 |

![Efficiency Pareto](assets/figures/efficiency_pareto_v4.png)
![LoRA Convergence](assets/figures/lora_loss_curve.png)

## Depth Sensor Noise Stress Test (`σ = 0.05m` Gaussian + `10%` Dropout, N=60)

| Condition | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Coll/ep | Premature Stop (%) |
|---|---|---:|---:|---:|---:|---:|
| Clean Depth | `G0_geom_baseline` | 85.0 | 79.2 | 85.0 | 5.80 | 3.3 |
| Noisy Depth | `G0_geom_baseline` | 76.7 | 71.0 | 76.7 | 1.68 | 1.7 |
| Clean Depth | `G3_7B_harness` | 0.0 | 0.0 | 81.7 | 10.28 | 0.0 |
| Noisy Depth | `G3_7B_harness` | 0.0 | 0.0 | 76.7 | 2.13 | 0.0 |
| Clean Depth | `G4_3B_harness_lora` | 78.3 | 58.4 | 78.3 | 10.07 | 0.0 |
| Noisy Depth | `G4_3B_harness_lora` | 78.3 | 52.9 | 78.3 | 1.10 | 0.0 |

![Noise Robustness](assets/figures/noise_robustness_v4.png)
![Qualitative Trajectories](assets/figures/qualitative_trajectories_v4.png)

## Semantic ObjectNav (Without Goal Coordinates)

To evaluate whether visual-language policies can navigate without GPS/PointGoal coordinates, we extend the framework to **coordinate-free Semantic ObjectNav** on the exact same scene-disjoint ReplicaCAD split (`45` Train / `15` Val / `30` Unseen Test = `60` unseen episodes, `10` episodes per category across `sofa`, `chair`, `table`, `tv_stand`, `potted_plant`, and `refrigerator`; `DTG ∈ [3.58m, 11.40m]`, `max_steps=80`, 1.0m AABB exterior navigable viewpoint success region, no oracle arrival cues).

- **Sensor-Only Frontier Memory (`src/frontier_memory.py`)**: Adds a lightweight 0.5m ego-odometry explored grid to tag candidate slots (`1..5`) and escape turns (`6/7`) as `unexplored frontier` vs. `visited`, without access to any ground-truth map or goal coordinates.
- **Stage 2 Trajectory Composition (`results/data_stats_v5.json`)**: `7B+Harness+Frontier` yielded `51` clean Train trajectories (`34.0%`, `986` steps), supplemented on Train with `99` Habitat `ShortestPathFollower` trajectories (`66.0%`, `1,364` steps) projected onto the identical 6-action Harness+Frontier visual interface (`150` Train trajectories / `2,350` step pairs; `24` Val trajectories / `359` step pairs).
- **Merged LoRA Deployment (`merge_and_unload()`)**: `O4_3B_harness_lora` merges LoRA weights into `Qwen2.5-VL-3B` before evaluation (`20/20` = `100.0%` action agreement on validation frames, reducing step latency by `34.4%` from `0.185 s` to `0.122 s`).

### 5-Group ObjectNav Benchmark (60 Unseen Episodes, 300 Rollouts)

| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O0_frontier_geom` | **15.0** | **8.8** | 21.7 | 16.9 | 14.5 | 5.21 | 2.23 | 85.0 | 0.002 | 0.00 |
| `O1_3B_free` | **0.0** | **0.0** | 8.3 | 7.4 | 9.9 | 5.46 | 76.90 | 0.0 | 0.145 | 7.07 |
| `O2_3B_harness` | **0.0** | **0.0** | 70.0 | 33.8 | 6.7 | 3.87 | 17.87 | 0.0 | 0.144 | 7.09 |
| `O3_7B_harness` | **0.0** | **0.0** | 35.0 | 24.0 | 11.6 | 4.63 | 13.52 | 1.7 | 0.178 | 15.59 |
| `O4_3B_harness_lora` | **31.7** | **20.2** | 35.0 | 24.1 | 43.9 | 2.71 | 9.07 | 36.7 | 0.123 | 7.28 |

### Per-Category Autonomous SR (%) (10 Episodes per Category)

| Category | `O0_frontier_geom` | `O1_3B_free` | `O2_3B_harness` | `O3_7B_harness` | `O4_3B_harness_lora` |
|---|---:|---:|---:|---:|---:|
| **Sofa** | 10.0 | 0.0 | 0.0 | 0.0 | **50.0** |
| **Chair** | 20.0 | 0.0 | 0.0 | 0.0 | **30.0** |
| **Table** | 20.0 | 0.0 | 0.0 | 0.0 | **30.0** |
| **TV Stand** | 0.0 | 0.0 | 0.0 | 0.0 | **10.0** |
| **Potted Plant** | 20.0 | 0.0 | 0.0 | 0.0 | **30.0** |
| **Refrigerator** | 20.0 | 0.0 | 0.0 | 0.0 | **40.0** |

![ObjectNav Metrics](assets/figures/objectnav_metrics_v5.png)
![ObjectNav Per-Category SR](assets/figures/objectnav_category_sr_v5.png)
![ObjectNav Qualitative](assets/figures/objectnav_qualitative_v5.png)

## Repository Structure
```text
on-device-vlm-nav/
├── assets/figures/          # 300-DPI evaluation figures
├── configs/                 # v4_config.yaml & scene_splits.json
├── results/                 # CSV tables, training log & full report_v4.md
├── scripts/                 # End-to-end reproduction scripts (Stages 1-4)
├── src/                     # Modular simulator, harness, VLM & metric core
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start & Full Reproduction
```bash
# 1. Download ReplicaCAD v1.6 & verify zero LFS pointer stubs
python scripts/download_data.py
# 2. Generate zero-leakage 45/15/30 scene splits & 90 fixed test episodes
python scripts/make_splits.py
# 3. Collect & filter 7B+Harness teacher rollouts on Train/Val
python scripts/collect_teacher_data.py --mode collect --split train --shard 0 --num_shards 1
python scripts/collect_teacher_data.py --mode collect --split val --shard 0 --num_shards 1
python scripts/collect_teacher_data.py --mode finalize --num_shards 1
# 4. Fine-tune Qwen2.5-VL-3B student with LoRA (select best Val loss)
python scripts/train_lora.py --epochs 3 --lr 1.5e-4
# 5. Evaluate all 5 groups (90 episodes each) + depth noise stress test
for g in G0_geom_baseline G1_3B_free G2_3B_harness G3_7B_harness G4_3B_harness_lora; do
  python scripts/evaluate_v4.py --group $g
done
python scripts/stress_test_noise.py
# 6. Regenerate PointGoal figures & summary tables
python scripts/generate_plots.py

# 7. Coordinate-Free Semantic ObjectNav (v5) reproduction
python scripts/make_objectnav_splits.py
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 0 --num_shards 2 --gpu 0
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 1 --num_shards 2 --gpu 1
python scripts/collect_objectnav_teacher.py --mode finalize --num_shards 2
python scripts/train_lora_objectnav.py --epochs 3 --lr 1.5e-4 --oversample_stop 3 --gpu 0
for g in O0_frontier_geom O1_3B_free O2_3B_harness O3_7B_harness O4_3B_harness_lora; do
  python scripts/evaluate_objectnav.py --group $g --gpu 0
done
python scripts/make_objectnav_report_and_plots.py
```

## Limitations
- **Behind-Wall Euclidean Goal Ambiguity**: Under standard PointGoal sensors, thin partition walls can create states where Euclidean distance `<1.0m` while geodesic distance `>3.0m`, occasionally triggering premature stopping without global room-graph memory.
- **Visual-Only ObjectNav & Sim-to-Real**: Current experiments use PointGoal coordinates with synthetic depth noise; extending to semantic ObjectNav under real RGB-D specular drop-offs and wheel-odometry drift remains future work.

## Deployment Notes
- **Merged LoRA Deployment Latency (`merge_and_unload()`)**: The main benchmark table reports `G4_3B_harness_lora` with dynamic unmerged PEFT adapters (`0.157 s/step`). On a controlled 10-episode benchmark (`rcad_test_000..009`), merging LoRA weights into the 3B backbone via `merge_and_unload()` reduces step latency by **36.4%** from `0.1605 s/step` to **`0.1020 s/step`** (`0.1102 s` per VLM call — **34.2% faster** than the `7B` teacher's `0.155 s/step`), while keeping `Peak VRAM = 7.28 GB` (**53.3% less** than `7B`'s `15.59 GB`), identical `8/10` Autonomous SR, and **`98.18%` (`269/274`)** step-level action agreement.
- **Why Collisions Decrease Under Depth Noise (`10.07 → 1.10/ep`)**: Both clean and noisy runs execute the same `evaluate_v4.py` collision-counting code path. Because `LocalObstacleMemory` evaluates the *minimum* depth inside each `0.36m` corridor, zero-mean Gaussian noise (`σ=0.05m`) introduces a one-sided conservative bias on the minimum clearance (`~0.10–0.15m` margin inflation), raising Harness intervention (`69.8% → 75.9%`) and breaking deterministic greedy corner-rubbing deadlocks (`≥10`-collision episodes in `G4` dropped from `13/60` to `1/60`, e.g., `rcad_test_030`, `rcad_test_014`, `rcad_test_022`).
