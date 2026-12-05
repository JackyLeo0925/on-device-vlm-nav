# v7 Report: Zero-Shot Cross-Dataset Transfer (ReplicaCAD → Real 3D Scans HM3D-v2 ObjectNav)

## 1. Evaluation Protocol
- **Dataset**: Official `objectnav_hm3d_v2` validation split (`120` fixed episodes across `35` real 3D-scanned HM3D houses, `seed=42`, `max_steps=80`, `do_sample=False`).
- **Splits**: `80` In-Taxonomy overlapping episodes (`chair → chair`, `couch → sofa`, `plant → potted plant`, `tv_monitor → TV stand`, 20 each) + `40` Open-Vocab unseen episodes (`bed`, `toilet`, 20 each); floor distribution: `{'same_floor': 95, 'cross_floor': 25}`.
- **Zero Fine-Tuning & Zero HM3D-Specific Hacks**: All ReplicaCAD-trained models are evaluated strictly zero-shot with the exact `v5/v6` Harness + 0.5m `FrontierMemory`, coordinate-free prompts, and no oracle arrival cues.

## 2. Overall & Subset Summary (120 Episodes × 5 Groups = 600 Rollouts)

| Subset | Group | N | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG | Coll/ep | PremStop | Clean Lat (s) | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | `H0_frontier_geom` | 120 | **5.8%** | **3.2%** | 9.2% | 10.6% | 6.45 | 1.27 | 94.2% | 0.003 | 0.00 |
| Overall | `H4_sft_v5` | 120 | **19.2%** | **10.5%** | 25.8% | 20.2% | 5.17 | 3.49 | 22.5% | 0.144 | 7.08 |
| Overall | `H5_offline_dpo` | 120 | **16.7%** | **8.6%** | 25.0% | 18.4% | 5.63 | 2.98 | 20.0% | 0.156 | 7.08 |
| Overall | `H7a_r2_noreplay` | 120 | **15.8%** | **8.7%** | 20.8% | 20.5% | 5.18 | 1.51 | 74.2% | 0.176 | 7.09 |
| Overall | `H7_online_dpo_r2` | 120 | **35.0%** | **16.7%** | 50.0% | 20.4% | 4.37 | 2.49 | 17.5% | 0.154 | 7.08 |
| In-Taxonomy (4) | `H0_frontier_geom` | 80 | **6.2%** | **3.6%** | 10.0% | 9.3% | 6.50 | 1.89 | 93.8% | 0.003 | 0.00 |
| In-Taxonomy (4) | `H4_sft_v5` | 80 | **21.2%** | **11.5%** | 31.2% | 20.4% | 5.04 | 4.21 | 20.0% | 0.144 | 7.08 |
| In-Taxonomy (4) | `H5_offline_dpo` | 80 | **17.5%** | **8.4%** | 30.0% | 17.1% | 5.57 | 4.45 | 15.0% | 0.156 | 7.08 |
| In-Taxonomy (4) | `H7a_r2_noreplay` | 80 | **20.0%** | **11.3%** | 25.0% | 23.3% | 4.67 | 2.25 | 68.8% | 0.170 | 7.09 |
| In-Taxonomy (4) | `H7_online_dpo_r2` | 80 | **35.0%** | **15.6%** | 56.2% | 19.5% | 3.96 | 3.39 | 13.8% | 0.154 | 7.08 |
| Open-Vocab (2) | `H0_frontier_geom` | 40 | **5.0%** | **2.3%** | 7.5% | 13.2% | 6.33 | 0.05 | 95.0% | 0.003 | 0.00 |
| Open-Vocab (2) | `H4_sft_v5` | 40 | **15.0%** | **8.4%** | 15.0% | 19.9% | 5.45 | 2.05 | 27.5% | 0.144 | 7.08 |
| Open-Vocab (2) | `H5_offline_dpo` | 40 | **15.0%** | **8.9%** | 15.0% | 21.0% | 5.75 | 0.03 | 30.0% | 0.156 | 7.08 |
| Open-Vocab (2) | `H7a_r2_noreplay` | 40 | **7.5%** | **3.6%** | 12.5% | 15.0% | 6.20 | 0.03 | 85.0% | 0.188 | 7.09 |
| Open-Vocab (2) | `H7_online_dpo_r2` | 40 | **35.0%** | **18.9%** | 37.5% | 22.1% | 5.18 | 0.70 | 25.0% | 0.154 | 7.08 |
| Same-Floor | `H0_frontier_geom` | 95 | **7.4%** | **4.0%** | 11.6% | 11.2% | 5.76 | 1.60 | 92.6% | 0.002 | 0.00 |
| Same-Floor | `H4_sft_v5` | 95 | **22.1%** | **12.0%** | 27.4% | 21.9% | 4.67 | 2.93 | 22.1% | 0.144 | 7.08 |
| Same-Floor | `H5_offline_dpo` | 95 | **20.0%** | **10.2%** | 28.4% | 18.9% | 5.15 | 3.74 | 20.0% | 0.156 | 7.08 |
| Same-Floor | `H7a_r2_noreplay` | 95 | **15.8%** | **8.6%** | 21.1% | 20.0% | 4.75 | 1.81 | 72.6% | 0.177 | 7.09 |
| Same-Floor | `H7_online_dpo_r2` | 95 | **36.8%** | **17.6%** | 52.6% | 21.3% | 3.92 | 2.61 | 17.9% | 0.154 | 7.08 |
| Cross-Floor | `H0_frontier_geom` | 25 | **0.0%** | **0.0%** | 0.0% | 8.5% | 9.07 | 0.04 | 100.0% | 0.003 | 0.00 |
| Cross-Floor | `H4_sft_v5` | 25 | **8.0%** | **4.8%** | 20.0% | 14.0% | 7.09 | 5.64 | 24.0% | 0.144 | 7.08 |
| Cross-Floor | `H5_offline_dpo` | 25 | **4.0%** | **2.6%** | 12.0% | 16.4% | 7.43 | 0.08 | 20.0% | 0.156 | 7.08 |
| Cross-Floor | `H7a_r2_noreplay` | 25 | **16.0%** | **9.3%** | 20.0% | 22.2% | 6.82 | 0.36 | 80.0% | 0.171 | 7.09 |
| Cross-Floor | `H7_online_dpo_r2` | 25 | **28.0%** | **13.1%** | 40.0% | 16.8% | 6.09 | 2.04 | 16.0% | 0.154 | 7.08 |

## 3. Per-Category Zero-Shot Autonomous SR (%) (20 Episodes / Class)

| Category | Split | `H0_frontier_geom` | `H4_sft_v5` | `H5_offline_dpo` | `H7a_r2_noreplay` | `H7_online_dpo_r2` |
|---|---|---:|---:|---:|---:|---:|
| **chair** | In-Taxonomy | 15.0% | 35.0% | 40.0% | 25.0% | 60.0% |
| **couch** | In-Taxonomy | 0.0% | 30.0% | 20.0% | 20.0% | 45.0% |
| **plant** | In-Taxonomy | 5.0% | 15.0% | 10.0% | 30.0% | 25.0% |
| **tv_monitor** | In-Taxonomy | 5.0% | 5.0% | 0.0% | 5.0% | 10.0% |
| **bed** | Open-Vocab | 5.0% | 15.0% | 10.0% | 5.0% | 35.0% |
| **toilet** | Open-Vocab | 5.0% | 15.0% | 20.0% | 10.0% | 35.0% |

## 4. Standalone Single-GPU Latency & VRAM (`clean_latency_v7.json`)

Measured on an idle RTX 4090 (zero concurrent jobs) on the same HM3D episode (`5` warmup steps + `20` timed steps) after `merge_and_unload()`:

| Group | Mean Step Latency (s) | Mean VLM Latency (s) | Control Frequency | Peak VRAM (GB) |
|---|---:|---:|---:|---:|
| `H4_sft_v5` | 0.1440 | 0.1304 | 6.94 Hz | 7.08 |
| `H5_offline_dpo` | 0.1563 | 0.1400 | 6.40 Hz | 7.08 |
| `H7_online_dpo_r2` | 0.1541 | 0.1382 | 6.49 Hz | 7.08 |

## 5. Real-House Failure-Mode Analysis (120 Episodes / Group)

| Group | Success (`Auto SR`) | Explore Timeout (80 steps) | Premature Stop (Far) | Missed Stop After Reaching (`FN_STOP`) | Premature Stop After Passing |
|---|---:|---:|---:|---:|---:|
| `H0_frontier_geom` | 7 (5.8%) | 0 (0.0%) | 109 (90.8%) | 0 (0.0%) | 4 (3.3%) |
| `H4_sft_v5` | 23 (19.2%) | 63 (52.5%) | 26 (21.7%) | 7 (5.8%) | 1 (0.8%) |
| `H5_offline_dpo` | 20 (16.7%) | 70 (58.3%) | 20 (16.7%) | 6 (5.0%) | 4 (3.3%) |
| `H7a_r2_noreplay` | 19 (15.8%) | 11 (9.2%) | 84 (70.0%) | 1 (0.8%) | 5 (4.2%) |
| **`H7_online_dpo_r2`** | **42 (35.0%)** | **42 (35.0%)** | **18 (15.0%)** | **15 (12.5%)** | **3 (2.5%)** |

### Key Findings & Failure Attribution
- **Online Failure Mining Generalizes; Offline DPO Regresses**: `H7_online_dpo_r2` improves Overall Auto SR by **+15.8 pp** over `H4_sft_v5` (`19.2% → 35.0%`) and **+18.3 pp** over `H5_offline_dpo` (`16.7% → 35.0%`), reaching the target (`Oracle SR`) in **50.0%** of real HM3D houses.
- **Cumulative Failure Replay Prevents Real-World Stopping Collapse**: Without Round-1 `FP_STOP` anchors, `H7a_r2_noreplay` suffers severe catastrophic forgetting on real scans (`PremStop = 74.2%` overall, `85.0%` on unseen open-vocab classes).
- **Open-Vocab & Cross-Floor Transfer**: On never-seen categories (`bed`, `toilet`), `H7_online_dpo_r2` reaches **35.0% Auto SR / 18.9% SPL** (`+20.0 pp` over SFT and Offline DPO) with near-perfect stopping conversion (`bed`: 7/8 reached; `toilet`: 7/7 reached). On 25 multi-floor episodes (zero stairs in ReplicaCAD training), `H7_online_dpo_r2` achieves **28.0% Auto SR / 40.0% Oracle SR**.
- **Primary Remaining Bottlenecks**:
  1. *Multi-room exploration horizon (`35.0%` timeout)*: Large real HM3D houses frequently exceed `max_steps=80`.
  2. *Taxonomy prompt mismatch on `tv_monitor`*: `H7` reaches **50.0% (10/20)** of `tv_monitor` goals (`Oracle SR`) but stops on only `2/10`, because ReplicaCAD's `"TV stand"` prompt does not match wall-mounted flatscreens or desktop monitors without stands.
  3. *Small/occluded `plant` stopping misses*: `H7` reaches **55.0% (11/20)** of plants but stops on `5/11` in cluttered real rooms.

