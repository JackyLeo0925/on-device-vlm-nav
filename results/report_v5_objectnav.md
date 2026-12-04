# v5 Coordinate-Free Semantic ObjectNav Report (ReplicaCAD Unseen Apartments)

## 1. Task Protocol & Fairness Constraints
- **Zero Goal Coordinates**: No agent receives GPS distance, goal bearing, or ground-truth map data. Inputs are strictly first-person RGB-D (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV), target category name, and self-odometry local memory (`LocalObstacleMemory` + 0.5m `FrontierMemory`).
- **Zero-Leakage Scene Splits**: Reused exact `v4` disjoint ReplicaCAD splits (`seed=42`: `45` Train / `15` Val / `30` Unseen Test; empty pairwise intersections verified).
- **Selected Target Categories (6)**: `sofa`, `chair`, `table`, `tv_stand`, `potted_plant`, `refrigerator` — verified present across all 90 scenes.
- **Evaluation Set**: `60` fixed unseen episodes (`10` per category, `max_steps=80`, greedy decoding `do_sample=False`, Habitat ObjectNav 1.0m AABB exterior navigable viewpoint success region, no oracle arrival cues).

## 2. Stage 2 Teacher Trajectory Collection & Data Composition
- **Train**: `7B+Harness` attempted `180` rollouts → `56` reached target → **`51` clean 7B trajectories kept** (`34.0%`). Supplemented with **`99` ShortestPathFollower trajectories** (`66.0%`) projected onto the identical 6-action Harness+Frontier interface. Total: **`150` trajectories (`2350` step pairs: `986` from 7B, `1364` from ShortestPath)**.
- **Val**: `7B+Harness` kept `10` clean trajectories (`41.67%`) + `14` ShortestPath (`58.33%`) = **`24` trajectories (`359` step pairs)**.

## 3. Stage 3 LoRA Distillation & `merge_and_unload()` Verification
- **Best Val Checkpoint**: Epoch `2`, step `660`, **`val_loss = 0.3443`**, `val_acc = 53.2%`, `val_stop_acc = 79.17%`, peak train VRAM `8.75 GB`.
- **Weight Merge Verification (`merge_and_unload()`)**: Checked `20` validation frames — action agreement **`20/20` (`100.0%`)**, step latency reduced by **`34.36%`** (`0.1854 s` → **`0.1217 s`**); standalone merged evaluation peak VRAM is **`7.28 GB`** (`53.3%` less than `7B`'s `15.59 GB`).

## 4. Main 5-Group ObjectNav Benchmark (60 Unseen Episodes, 300 Rollouts)

| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O0_frontier_geom` | **15.0%** | **8.8%** | 21.7% | 16.9% | 14.5% | 5.21 | 2.23 | 85.0% | 0.002 | 0.00 |
| `O1_3B_free` | **0.0%** | **0.0%** | 8.3% | 7.4% | 9.9% | 5.46 | 76.90 | 0.0% | 0.145 | 7.07 |
| `O2_3B_harness` | **0.0%** | **0.0%** | 70.0% | 33.8% | 6.7% | 3.87 | 17.87 | 0.0% | 0.144 | 7.09 |
| `O3_7B_harness` | **0.0%** | **0.0%** | 35.0% | 24.0% | 11.6% | 4.63 | 13.52 | 1.7% | 0.178 | 15.59 |
| `O4_3B_harness_lora` | **31.7%** | **20.2%** | 35.0% | 24.1% | 43.9% | 2.71 | 9.07 | 36.7% | 0.123 | 7.28 |

## 5. Per-Category Autonomous SR (%) Breakdown (10 Episodes per Category)

| Category | `O0_frontier_geom` | `O1_3B_free` | `O2_3B_harness` | `O3_7B_harness` | `O4_3B_harness_lora` |
|---|---:|---:|---:|---:|---:|
| **Sofa** | 10.0% | 0.0% | 0.0% | 0.0% | 50.0% |
| **Chair** | 20.0% | 0.0% | 0.0% | 0.0% | 30.0% |
| **Table** | 20.0% | 0.0% | 0.0% | 0.0% | 30.0% |
| **TV Stand** | 0.0% | 0.0% | 0.0% | 0.0% | 10.0% |
| **Potted Plant** | 20.0% | 0.0% | 0.0% | 0.0% | 30.0% |
| **Refrigerator** | 20.0% | 0.0% | 0.0% | 0.0% | 40.0% |
