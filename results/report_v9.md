# v9 Report: External Open-Source Baselines Head-to-Head on HM3D-v2 Real 3D Scans (N=120, max_steps=250)

## 1. Fair Evaluation Protocol
- **Identical Benchmark**: Official `objectnav_hm3d_v2` validation split (`120` fixed episodes across `35` real HM3D houses; `80` In-Taxonomy 4 classes + `40` Open-Vocab `bed`/`toilet`; `95` same-floor + `25` cross-floor).
- **Identical Constraints**: `max_steps=250`, `'TV'` prompt alignment, `1.15m / -15°` RGB-D camera, 6-action space, zero goal coordinates, zero arrival cues, strict official Habitat viewpoint criterion (`DTG <= 0.35m`), deterministic greedy decoding.
- **External Baselines**:
  1. `B1_vlmnav_7b`: Zero-shot **VLMnav** visual-action-marker paradigm on `Qwen2.5-VL-7B-Instruct` (~15.6 GB VRAM).
  2. `B2_frontier_owlv2`: Modular **CoW/FBE-Detector** paradigm (`FrontierMemory` + `google/owlv2-base-patch16-ensemble` open-vocab detector, fixed `score >= 0.25`, depth-median `<= 1.2m` stop & bearing-guided approach).

## 2. 5-Group Head-to-Head Summary (Overall & Subsets)

| Subset | Group | N | Auto SR [95% CI] | Auto SPL [95% CI] | Oracle SR | Final DTG (m) | Coll/ep | PremStop | Clean Lat (s) | FPS | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | `B1_vlmnav_7b` | 120 | **7.5%** [3.3, 12.5] | 3.4% [1.3, 6.0] | 35.0% | 5.05 | 29.74 | 3.3% | 0.1442 | 6.9 | 15.57 |
| Overall | `B2_frontier_owlv2` | 120 | **10.8%** [5.8, 16.7] | 7.1% [3.4, 11.2] | 13.3% | 6.20 | 12.78 | 15.0% | 0.0725 | 13.8 | 0.92 |
| Overall | `H4_sft_v5_250` | 120 | **23.3%** [15.8, 30.8] | 11.2% [7.2, 15.8] | 30.0% | 5.25 | 17.68 | 25.0% | 0.1440 | 6.9 | 7.08 |
| Overall | `H5_offline_dpo_250` | 120 | **23.3%** [15.8, 30.8] | 10.1% [6.2, 14.5] | 30.8% | 5.32 | 9.96 | 20.8% | 0.1563 | 6.4 | 7.08 |
| Overall | `H7_online_dpo_r2_250` | 120 | **48.3%** [39.2, 57.5] | 18.8% [14.4, 23.4] | 58.3% | 3.56 | 15.02 | 21.7% | 0.1541 | 6.5 | 7.08 |
| In-Taxonomy (4) | `B1_vlmnav_7b` | 80 | **5.0%** [1.2, 10.0] | 1.8% [0.1, 4.3] | 37.5% | 4.72 | 34.09 | 3.8% | 0.1442 | 6.9 | 15.57 |
| In-Taxonomy (4) | `B2_frontier_owlv2` | 80 | **11.2%** [5.0, 18.8] | 7.6% [2.9, 13.0] | 15.0% | 6.21 | 19.16 | 8.8% | 0.0725 | 13.8 | 0.92 |
| In-Taxonomy (4) | `H4_sft_v5_250` | 80 | **23.8%** [15.0, 33.8] | 11.8% [6.8, 17.2] | 33.8% | 5.32 | 19.49 | 20.0% | 0.1440 | 6.9 | 7.08 |
| In-Taxonomy (4) | `H5_offline_dpo_250` | 80 | **22.5%** [13.8, 32.5] | 9.5% [5.0, 14.7] | 33.8% | 5.42 | 14.93 | 13.8% | 0.1563 | 6.4 | 7.08 |
| In-Taxonomy (4) | `H7_online_dpo_r2_250` | 80 | **48.8%** [37.5, 60.0] | 17.8% [12.7, 23.3] | 61.2% | 3.31 | 19.99 | 18.8% | 0.1541 | 6.5 | 7.08 |
| Open-Vocab (2) | `B1_vlmnav_7b` | 40 | **12.5%** [2.5, 22.5] | 6.6% [1.7, 12.8] | 30.0% | 5.72 | 21.05 | 2.5% | 0.1442 | 6.9 | 15.57 |
| Open-Vocab (2) | `B2_frontier_owlv2` | 40 | **10.0%** [2.5, 20.0] | 6.1% [1.1, 12.3] | 10.0% | 6.16 | 0.00 | 27.5% | 0.0725 | 13.8 | 0.92 |
| Open-Vocab (2) | `H4_sft_v5_250` | 40 | **22.5%** [10.0, 35.0] | 10.1% [3.6, 18.1] | 22.5% | 5.10 | 14.07 | 35.0% | 0.1440 | 6.9 | 7.08 |
| Open-Vocab (2) | `H5_offline_dpo_250` | 40 | **25.0%** [12.5, 40.0] | 11.4% [4.2, 20.2] | 25.0% | 5.14 | 0.03 | 35.0% | 0.1563 | 6.4 | 7.08 |
| Open-Vocab (2) | `H7_online_dpo_r2_250` | 40 | **47.5%** [32.5, 62.5] | 20.6% [12.3, 29.6] | 52.5% | 4.06 | 5.08 | 27.5% | 0.1541 | 6.5 | 7.08 |
| Same-Floor | `B1_vlmnav_7b` | 95 | **9.5%** [4.2, 15.8] | 4.3% [1.6, 7.6] | 41.0% | 4.63 | 35.90 | 4.2% | 0.1442 | 6.9 | 15.57 |
| Same-Floor | `B2_frontier_owlv2` | 95 | **12.6%** [6.3, 20.0] | 8.0% [3.9, 12.8] | 15.8% | 5.52 | 16.13 | 14.7% | 0.0725 | 13.8 | 0.92 |
| Same-Floor | `H4_sft_v5_250` | 95 | **25.3%** [16.8, 33.7] | 12.4% [7.7, 17.7] | 30.5% | 4.95 | 15.93 | 24.2% | 0.1440 | 6.9 | 7.08 |
| Same-Floor | `H5_offline_dpo_250` | 95 | **25.3%** [16.8, 34.7] | 11.5% [6.8, 16.9] | 31.6% | 5.05 | 12.56 | 17.9% | 0.1563 | 6.4 | 7.08 |
| Same-Floor | `H7_online_dpo_r2_250` | 95 | **49.5%** [39.0, 60.0] | 19.6% [14.3, 25.2] | 59.0% | 3.41 | 14.68 | 20.0% | 0.1541 | 6.5 | 7.08 |
| Cross-Floor | `B1_vlmnav_7b` | 25 | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 12.0% | 6.68 | 6.36 | 0.0% | 0.1442 | 6.9 | 15.57 |
| Cross-Floor | `B2_frontier_owlv2` | 25 | **4.0%** [0.0, 12.0] | 3.6% [0.0, 10.8] | 4.0% | 8.77 | 0.04 | 16.0% | 0.0725 | 13.8 | 0.92 |
| Cross-Floor | `H4_sft_v5_250` | 25 | **16.0%** [4.0, 32.0] | 6.9% [0.5, 14.5] | 28.0% | 6.36 | 24.36 | 28.0% | 0.1440 | 6.9 | 7.08 |
| Cross-Floor | `H5_offline_dpo_250` | 25 | **16.0%** [4.0, 32.0] | 4.8% [0.5, 11.1] | 28.0% | 6.35 | 0.08 | 32.0% | 0.1563 | 6.4 | 7.08 |
| Cross-Floor | `H7_online_dpo_r2_250` | 25 | **44.0%** [24.0, 64.0] | 15.5% [7.4, 24.4] | 56.0% | 4.14 | 16.28 | 28.0% | 0.1541 | 6.5 | 7.08 |

## 3. Per-Category Auto SR (%) (20 Episodes / Class)

| Category | Split | `B1` VLMnav-7B | `B2` Frontier-OWLv2 | `H4` SFT | `H5` Offline DPO | **`H7` Online R2+Replay (Ours)** |
|---|---|---:|---:|---:|---:|---:|
| **chair** | In-Taxonomy | 0.0% | 20.0% | 40.0% | 45.0% | **65.0%** |
| **couch** | In-Taxonomy | 15.0% | 5.0% | 35.0% | 30.0% | **55.0%** |
| **plant** | In-Taxonomy | 0.0% | 0.0% | 15.0% | 10.0% | **35.0%** |
| **tv_monitor** | In-Taxonomy | 5.0% | 20.0% | 5.0% | 5.0% | **40.0%** |
| **bed** | Open-Vocab | 25.0% | 10.0% | 15.0% | 15.0% | **35.0%** |
| **toilet** | Open-Vocab | 0.0% | 10.0% | 30.0% | 35.0% | **60.0%** |

## 4. Exact Two-Sided McNemar Significance Tests (`H7` vs. External Baselines)

| Subset | Comparison | N | H7 SR (%) | Baseline SR (%) | Δ (pp) | Discordant (`n10/n01`) | McNemar Exact `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| Overall | H7 (3B Ours) vs B1 (VLMnav-7B) | 120 | 48.3% | 7.5% | +40.8 | 51/2 | **0.000000** |
| Overall | H7 (3B Ours) vs B2 (Frontier-OWLv2) | 120 | 48.3% | 10.8% | +37.5 | 48/3 | **0.000000** |
| In-Taxonomy (4) | H7 (3B Ours) vs B1 (VLMnav-7B) | 80 | 48.8% | 5.0% | +43.8 | 36/1 | **0.000000** |
| In-Taxonomy (4) | H7 (3B Ours) vs B2 (Frontier-OWLv2) | 80 | 48.8% | 11.2% | +37.5 | 32/2 | **0.000000** |
| Open-Vocab (2) | H7 (3B Ours) vs B1 (VLMnav-7B) | 40 | 47.5% | 12.5% | +35.0 | 15/1 | **0.000519** |
| Open-Vocab (2) | H7 (3B Ours) vs B2 (Frontier-OWLv2) | 40 | 47.5% | 10.0% | +37.5 | 16/1 | **0.000275** |
| Same-Floor | H7 (3B Ours) vs B1 (VLMnav-7B) | 95 | 49.5% | 9.5% | +40.0 | 40/2 | **0.000000** |
| Same-Floor | H7 (3B Ours) vs B2 (Frontier-OWLv2) | 95 | 49.5% | 12.6% | +36.8 | 38/3 | **0.000000** |
| Cross-Floor | H7 (3B Ours) vs B1 (VLMnav-7B) | 25 | 44.0% | 0.0% | +44.0 | 11/0 | **0.000977** |
| Cross-Floor | H7 (3B Ours) vs B2 (Frontier-OWLv2) | 25 | 44.0% | 4.0% | +40.0 | 10/0 | **0.001953** |
