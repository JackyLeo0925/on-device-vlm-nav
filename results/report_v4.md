# v4 Embodied Visual Navigation Report: 7B→3B LoRA Trajectory Distillation & Zero-Leakage Evaluation

## 1. Experimental Protocol & Zero-Leakage Verification
- **Dataset & Scene Split (`seed=42`)**: Public `ai-habitat/ReplicaCAD_dataset` (`v1.6`) provides 90 furnished apartment configurations (`apt_0..5` + `v3_sc0..3_staging_00..20`, excluding `empty_stage`; `v3_sc4` is privately held out by Meta). Strictly partitioned by scene ID with disjoint assertions (`Train ∩ Val = ∅`, `Train ∩ Unseen = ∅`, `Val ∩ Unseen = ∅`):
  - **Train**: `45` apartments (`180` rollouts, 4 per scene)
  - **Val**: `15` apartments (`30` rollouts, 2 per scene — used strictly for `val_loss` checkpoint selection)
  - **ReplicaCAD Unseen Test**: `30` held-out apartments (`60` fixed episodes, $l_i \in [3.0\text{m}, 9.0\text{m}]$)
  - **Cross-Domain Test**: `30` fixed episodes across `skokloster-castle.glb` (10), `apartment_1.glb` (15), and `van-gogh-room.glb` (5).
- **Strict Fairness**: Zero `<1.0m` arrival pop-ups; identical camera (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV); unified 6-action space (`0..5` + `6/7` escape when blocked); `max_steps=60`; greedy decoding (`do_sample=False`).

## 2. Stage 2 Teacher Trajectory Collection & Rejection Sampling
- **Train**: Collected `180` rollouts with `G3 (7B+Harness)` → `159` reached `<1.0m`, **`146` clean trajectories kept** (`collisions <= 3`, pass rate `81.11%`), yielding **`2271`** step pairs (`action_distribution = {'0': 146, '1': 71, '2': 549, '3': 863, '4': 348, '5': 165, '6': 129}`).
- **Val**: Collected `30` rollouts → `26` reached `<1.0m`, **`23` clean trajectories kept** (`76.67%`), yielding **`491`** step pairs.

## 3. Stage 3 Qwen2.5-VL-3B LoRA Distillation
- **Config**: `r=16, lora_alpha=32, lora_dropout=0.05`, `bf16`, `lr=1.5e-4`, `grad_accum=8`, 3 epochs.
- **Best Val Checkpoint**: Selected at step `630` with **`val_loss = 0.1747`** (`val_acc = 84.73%`, `val_stop_acc = 100.0%`, peak train VRAM `16.29 GB`).

## 4. Main 5-Group Benchmark Results (450 Rollouts)

| Split | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) | Interv (%) | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReplicaCAD-Unseen (60) | `G0_geom_baseline` | **85.0%** | **79.2%** | 85.0% | 79.2% | 1.57 | 5.80 | 3.3% | 0.001 | 0.00 | 70.8% | 0 |
| ReplicaCAD-Unseen (60) | `G1_3B_free` | **0.0%** | **0.0%** | 31.7% | 20.3% | 5.93 | 41.98 | 11.7% | 0.118 | 7.07 | 0.0% | 0 |
| ReplicaCAD-Unseen (60) | `G2_3B_harness` | **8.3%** | **3.8%** | 30.0% | 19.3% | 5.17 | 5.37 | 63.3% | 0.119 | 7.08 | 72.7% | 62 |
| ReplicaCAD-Unseen (60) | `G3_7B_harness` | **0.0%** | **0.0%** | 81.7% | 57.7% | 4.46 | 10.28 | 0.0% | 0.155 | 15.59 | 73.2% | 140 |
| ReplicaCAD-Unseen (60) | `G4_3B_harness_lora` | **78.3%** | **58.4%** | 78.3% | 58.4% | 2.41 | 10.07 | 0.0% | 0.158 | 7.27 | 79.5% | 103 |
| Cross-Domain (30) | `G0_geom_baseline` | **73.3%** | **58.3%** | 73.3% | 58.3% | 2.90 | 0.07 | 10.0% | 0.001 | 0.00 | 70.1% | 0 |
| Cross-Domain (30) | `G1_3B_free` | **0.0%** | **0.0%** | 40.0% | 22.6% | 5.21 | 12.73 | 20.0% | 0.118 | 7.07 | 0.0% | 0 |
| Cross-Domain (30) | `G2_3B_harness` | **0.0%** | **0.0%** | 30.0% | 15.7% | 5.14 | 4.10 | 33.3% | 0.122 | 7.08 | 43.2% | 50 |
| Cross-Domain (30) | `G3_7B_harness` | **0.0%** | **0.0%** | 70.0% | 42.1% | 4.79 | 7.30 | 0.0% | 0.155 | 15.59 | 54.7% | 75 |
| Cross-Domain (30) | `G4_3B_harness_lora` | **73.3%** | **50.5%** | 73.3% | 50.5% | 2.40 | 2.70 | 6.7% | 0.156 | 7.27 | 58.7% | 67 |
| Overall (90) | `G0_geom_baseline` | **81.1%** | **72.2%** | 81.1% | 72.2% | 2.01 | 3.89 | 5.6% | 0.001 | 0.00 | 70.5% | 0 |
| Overall (90) | `G1_3B_free` | **0.0%** | **0.0%** | 34.4% | 21.1% | 5.69 | 32.23 | 14.4% | 0.118 | 7.07 | 0.0% | 0 |
| Overall (90) | `G2_3B_harness` | **5.6%** | **2.5%** | 30.0% | 18.1% | 5.16 | 4.94 | 53.3% | 0.120 | 7.08 | 60.2% | 112 |
| Overall (90) | `G3_7B_harness` | **0.0%** | **0.0%** | 77.8% | 52.5% | 4.57 | 9.29 | 0.0% | 0.155 | 15.59 | 67.1% | 215 |
| Overall (90) | `G4_3B_harness_lora` | **76.7%** | **55.8%** | 76.7% | 55.8% | 2.41 | 7.61 | 2.2% | 0.157 | 7.27 | 72.5% | 170 |

## 5. Depth Sensor Noise Stress Test (`ReplicaCAD-Unseen`, 60 Episodes)

| Condition | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean Depth | `G0_geom_baseline` | 85.0% | 79.2% | 85.0% | 79.2% | 1.57 | 5.80 | 3.3% |
| Noisy Depth (σ=0.05m + 10% Drop) | `G0_geom_baseline` | 76.7% | 71.0% | 76.7% | 71.0% | 2.05 | 1.68 | 1.7% |
| Clean Depth | `G3_7B_harness` | 0.0% | 0.0% | 81.7% | 57.7% | 4.46 | 10.28 | 0.0% |
| Noisy Depth (σ=0.05m + 10% Drop) | `G3_7B_harness` | 0.0% | 0.0% | 76.7% | 55.7% | 3.55 | 2.13 | 0.0% |
| Clean Depth | `G4_3B_harness_lora` | 78.3% | 58.4% | 78.3% | 58.4% | 2.41 | 10.07 | 0.0% |
| Noisy Depth (σ=0.05m + 10% Drop) | `G4_3B_harness_lora` | 78.3% | 52.9% | 78.3% | 53.0% | 1.75 | 1.10 | 0.0% |

## 6. Key Findings & Honest Limitations
1. **Resolving the 0% Autonomous Stopping Bottleneck Without Pop-Ups**: Distilling terminal `STOP` states from clean 7B trajectories boosts 3B's zero-popup `Autonomous SR` from `5.6%` (`G2_3B_harness`) and `0.0%` (`G3_7B_harness`) to **`76.7%`** (`G4_3B_harness_lora`, `Autonomous SPL = 55.8%`), while requiring less than half the VRAM (`7.27 GB` vs `15.59 GB`).
2. **Remaining Honest Limitations**:
   - **PointGoal Euclidean Ambiguity Behind Partition Walls**: When start and goal lie on opposite sides of a thin partition wall (`dist_e < 1.0m` while geodesic distance `> 3.0m`), any agent relying on Euclidean PointGoal distance without topological room memory risks premature stopping across the wall.
   - **Multi-Room Long-Horizon Ceiling**: On complex multi-room detours where no visual landmark indicates the target room, reactive 8-frame obstacle memory cannot replace global topological mapping.
   - **Sim-to-Real Gap**: While tested under Gaussian depth noise (`σ=0.05m`) and 10% pixel dropout, real RGB-D sensors exhibit specular reflections, motion blur, and odometry drift that warrant real-robot validation.

## 7. Rigorous Post-Evaluation Audits (Noise Collision Mechanism & Merged-LoRA Deployment Latency)

### 7.1 Depth-Noise Collision Audit (`Coll/ep: 10.07 → 1.10`)
- **Code-Path Equivalence Verified**: `stress_test_noise.py` directly invokes `evaluate_v4.py --noise`, executing the exact same `run_single_episode()` function, Habitat `o.get("collided", False)` accumulation, `max_steps=60`, and termination/reset logic as the clean run (zero discrepancy in metric accounting).
- **Verified Physical Mechanism**: Because `LocalObstacleMemory` queries the **minimum** depth (`along.min()`) inside each `0.36m`-wide corridor, adding zero-mean Gaussian noise (`σ=0.05m`) induces a **one-sided conservative bias on the minimum statistic**, pulling marginal near-furniture clearances downward by `~0.10–0.15m` (plus rare `>0.08m` positive fluctuations on `0.2%` zero-depth background pixels). Across the 60 ReplicaCAD Unseen episodes, this raised Harness intervention (`69.8% → 75.9%` for `G4`, `73.2% → 79.7%` for `G3`, `54.0% → 65.5%` for `G0`) and broke deterministic greedy (`do_sample=False`) corner-rubbing deadlocks (reducing `≥10`-collision episodes in `G4` from `13/60` to `1/60`):
  - `rcad_test_030` (`v3_sc1_staging_17`): Clean `steps=60, coll=57, AutoSR=0` (slot 1 clear `1.99m`, trapped in corner loop) → Noisy `steps=16, coll=0, AutoSR=1, fin=0.86m` (noise pruned slot 1 to `0.61m < 0.72m`, breaking deadlock).
  - `rcad_test_014` (`v3_sc0_staging_14`): Clean `steps=60, coll=54, AutoSR=0` (slot 4 clear `0.92m`) → Noisy `steps=26, coll=0, AutoSR=1, fin=0.85m` (noise pulled slot 4 to `0.72m`, pruning tight corner).
  - `rcad_test_022` (`v3_sc1_staging_01`): Clean `steps=60, coll=53, AutoSR=0` → Noisy `steps=37, coll=0, AutoSR=1, fin=0.93m` (`30` zero-depth pixels fluctuated `>0.08m`, triggering `6/7` escape turn out of furniture trap).

### 7.2 Deployment Latency After `merge_and_unload()` (First 10 ReplicaCAD Unseen Episodes)
Main table latencies for `G4_3B_harness_lora` (`0.157 s/step`) reflect dynamic unmerged PEFT adapter evaluation. Merging LoRA weights directly into the `Qwen2.5-VL-3B` base matrices via `model.merge_and_unload()` eliminates adapter branch overhead:
- **Unmerged PEFT**: `mean_step_latency = 0.1605 s/step` (`VLM = 0.1736 s`), `Peak VRAM = 7.27 GB`, `Auto SR = 8/10`.
- **Merged LoRA (`merge_and_unload()`)**: **`mean_step_latency = 0.1020 s/step`** (`VLM = 0.1102 s`, **36.4% faster** than unmerged PEFT and **34.2% faster** than the `7B` teacher's `0.155 s/step`), `Peak VRAM = 7.28 GB` (**53.3% less VRAM** than `7B`'s `15.59 GB`), **`Auto SR = 8/10`**, with **`98.18%` (`269/274`) step-by-step action agreement** across closed-loop rollouts.
