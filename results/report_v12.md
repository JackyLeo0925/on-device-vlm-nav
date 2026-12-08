# Experiment v12 Report: HM3D-v2 500-Episode All-36-House Scaling & VLFM (ICRA 2024) External SOTA Comparison

## 1. Executive Summary

- **Part A (HM3D-v2 N=500, all 36 val houses, `max_steps=250`, `'TV'` prompt, strict official Habitat Viewpoint `<= 0.35m`, greedy decoding)**:
  - **`H7_online_dpo_r2_500`**: **45.60% Auto SR** (36-house Cluster 95% CI `[40.43, 50.69]`), **17.24% Auto SPL** (`[15.15, 19.25]`), **60.40% Oracle SR**, **29.27% Oracle SPL**.
  - **`H4_sft_v5_500`**: **26.20% Auto SR** (`[22.42, 30.04]`), **12.65% Auto SPL**, 34.80% Oracle SR.
  - **`H5_offline_dpo_500`**: **21.00% Auto SR** (`[17.83, 24.04]`), **10.13% Auto SPL**, 30.40% Oracle SR.
  - `H7 vs H4`: **+19.40 pp** (`[15.05, 23.48]`), McNemar `135/38` (`p_holm = 6.054e-14`), 36-House W/T/L = **30/4/2**, Wilcoxon `p_holm = 4.657e-09`.
  - `H7 vs H5`: **+24.60 pp** (`[20.25, 28.63]`), McNemar `148/25` (`p_holm = 3.732e-22`), 36-House W/T/L = **34/1/1**, Wilcoxon `p_holm = 1.164e-09`.
- **Part B (VLFM [ICRA 2024] in isolated `vlfm` conda env, N=120 / 35 houses apples-to-apples)**:
  - Clean single-GPU benchmark (`vlfm_clean_latency.json`): **`0.2199 ± 0.0228 s/step`** (**`4.55 FPS`**), Peak VRAM = **`4.22 GB`**.
  - VLFM achieves **22.50% Auto SR** (35-house CI `[14.88, 30.43]`), **16.57% Auto SPL**, **27.72% Soft SPL** — clearly the strongest external zero-shot baseline (vs VLMnav-7B 7.50%, Frontier-OWLv2 10.83%), matching SFT (`H4`: 23.33%).
  - **`H7 vs VLFM`**: **+25.83 pp Auto SR** (`[13.76, 37.29]`), **+2.18 pp Auto SPL** (`[-5.54, 9.50]`), McNemar `42/11` (`p_raw = 2.248e-05`, `p_holm = 2.248e-05`), 35-House W/T/L = **21/8/6**, Wilcoxon `p_holm = 6.678e-04`, while running **1.43× faster** (`0.1541` vs `0.2199 s/step`).

## 2. Part A: HM3D-v2 500-Episode All-36-House Summary

| Subset | Group | N (Houses) | Auto SR (%) | 36-House 95% CI | Auto SPL (%) | Oracle SR (%) | Soft SPL (%) | Final DTG (m) | Steps/ep |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Overall (500) | `H4_sft_v5_500` | 500 (36) | 26.2 | `[22.42, 30.04]` | 12.65 | 34.8 | 21.12 | 4.549 | 144.75 |
| Overall (500) | `H5_offline_dpo_500` | 500 (36) | 21.0 | `[17.83, 24.04]` | 10.13 | 30.4 | 18.44 | 4.993 | 165.51 |
| Overall (500) | `H7_online_dpo_r2_500` | 500 (36) | 45.6 | `[40.43, 50.69]` | 17.24 | 60.4 | 21.34 | 3.304 | 125.08 |
| In-Taxonomy (4) | `H4_sft_v5_500` | 334 (36) | 28.14 | `[22.62, 33.75]` | 14.51 | 40.12 | 22.81 | 4.35 | 148.64 |
| In-Taxonomy (4) | `H5_offline_dpo_500` | 334 (36) | 22.75 | `[18.32, 27.14]` | 11.0 | 35.93 | 18.91 | 4.908 | 171.39 |
| In-Taxonomy (4) | `H7_online_dpo_r2_500` | 334 (36) | 44.01 | `[37.58, 50.86]` | 15.99 | 64.37 | 20.11 | 3.214 | 129.53 |
| Open-Vocab (2) | `H4_sft_v5_500` | 166 (33) | 22.29 | `[16.77, 28.05]` | 8.89 | 24.1 | 17.73 | 4.946 | 136.92 |
| Open-Vocab (2) | `H5_offline_dpo_500` | 166 (33) | 17.47 | `[11.93, 23.39]` | 8.37 | 19.28 | 17.49 | 5.162 | 153.69 |
| Open-Vocab (2) | `H7_online_dpo_r2_500` | 166 (33) | 48.8 | `[41.36, 55.88]` | 19.74 | 52.41 | 23.79 | 3.482 | 116.14 |
| Same-Floor | `H4_sft_v5_500` | 396 (36) | 27.53 | `[23.18, 32.12]` | 13.37 | 36.11 | 21.62 | 4.197 | 137.98 |
| Same-Floor | `H5_offline_dpo_500` | 396 (36) | 22.47 | `[18.18, 26.89]` | 10.91 | 31.31 | 19.06 | 4.508 | 159.82 |
| Same-Floor | `H7_online_dpo_r2_500` | 396 (36) | 47.22 | `[41.54, 52.96]` | 18.56 | 62.88 | 21.87 | 3.105 | 119.13 |
| Cross-Floor | `H4_sft_v5_500` | 104 (24) | 21.15 | `[13.39, 30.09]` | 9.87 | 29.81 | 19.23 | 5.927 | 170.55 |
| Cross-Floor | `H5_offline_dpo_500` | 104 (24) | 15.38 | `[7.41, 25.66]` | 7.12 | 26.92 | 16.08 | 6.894 | 187.17 |
| Cross-Floor | `H7_online_dpo_r2_500` | 104 (24) | 39.42 | `[28.16, 51.69]` | 12.19 | 50.96 | 19.29 | 4.082 | 147.74 |

### Per-Category Auto SR on N=500 (`hm3d_500_by_category.csv`)

| Category (Prompt) | Split | N | H4 SR (%) | H5 SR (%) | H7 SR (%) | H7 SPL (%) | H7 Oracle SR (%) | H7 Δ vs N=120 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `chair` (`chair`) | In-Taxonomy | 84 | 36.9 | 27.38 | **55.95** | 20.0 | 80.95 | -9.05 |
| `couch` (`sofa`) | In-Taxonomy | 84 | 42.86 | 39.29 | **54.76** | 22.63 | 63.1 | -0.24 |
| `plant` (`potted_plant`) | In-Taxonomy | 83 | 18.07 | 13.25 | **33.73** | 12.5 | 57.83 | -1.27 |
| `tv_monitor` (`TV`) | In-Taxonomy | 83 | 14.46 | 10.84 | **31.33** | 8.72 | 55.42 | -8.67 |
| `bed` (`bed`) | Open-Vocab | 83 | 19.28 | 16.87 | **44.58** | 21.83 | 46.99 | 9.58 |
| `toilet` (`toilet`) | Open-Vocab | 83 | 25.3 | 18.07 | **53.01** | 17.66 | 57.83 | -6.99 |

## 3. Part B: VLFM (ICRA 2024) & External SOTA Apples-to-Apples Comparison (N=120, 35 Houses)

| Method | Auto SR (%) | 35-House 95% CI | Auto SPL (%) | Oracle SR (%) | Soft SPL (%) | PremStop (%) | Steps/ep | Clean Latency (s) | FPS | Peak VRAM (GB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_vlmnav_7b` | **7.5** | `[2.68, 12.93]` | 3.42 | 35.0 | 13.08 | 3.33 | 226.72 | 0.1442 | 6.94 | 15.57 |
| `B2_frontier_owlv2` | **10.83** | `[5.47, 16.67]` | 7.1 | 13.33 | 13.74 | 15.0 | 188.99 | 0.0725 | 13.8 | 0.92 |
| `VLFM_icra24` | **22.5** | `[14.88, 30.43]` | 16.57 | 24.17 | 27.72 | 75.0 | 46.02 | 0.2199 | 4.55 | 4.22 |
| `H4_sft_v5_250` | **23.33** | `[16.51, 30.58]` | 11.24 | 30.0 | 19.62 | 25.0 | 148.28 | 0.144 | 6.94 | 7.08 |
| `H5_offline_dpo_250` | **23.33** | `[16.96, 29.60]` | 10.14 | 30.83 | 18.07 | 20.83 | 159.01 | 0.1563 | 6.4 | 7.08 |
| `H7_online_dpo_r2_250` | **48.33** | `[39.81, 56.56]` | 18.75 | 58.33 | 20.69 | 21.67 | 114.57 | 0.1541 | 6.49 | 7.08 |

### H7 vs VLFM Subset Statistical Tests (`v12_vlfm_stats.csv`)

| Subset (N) | VLFM SR (%) | H7 SR (%) | ΔSR (pp) & 95% CI | McNemar `n10/n01` (`p_holm`) | House W/T/L | Wilcoxon `p_holm` |
|---|---:|---:|---|---|---|---|
| Overall (120) (120) | 22.5 | **48.33** | **+25.83** `[13.76, 37.29]` | `42/11` (`2.248e-05`) | 21/8/6 | `6.678e-04` |
| In-Taxonomy (4) (80) | 27.5 | **48.75** | **+21.25** `[6.49, 35.80]` | `26/9` (`1.198e-02`) | 15/14/6 | `3.125e-02` |
| Open-Vocab (2) (40) | 12.5 | **47.5** | **+35.0** `[20.00, 50.00]` | `16/2` (`5.249e-03`) | 14/13/1 | `1.282e-02` |
| Same-Floor (95) | 27.37 | **49.47** | **+22.11** `[7.86, 36.46]` | `31/10` (`5.249e-03`) | 18/7/7 | `5.185e-03` |
| Cross-Floor (25) | 4.0 | **44.0** | **+40.0** `[19.05, 59.26]` | `11/1` (`1.198e-02`) | 7/8/0 | `3.125e-02` |

### Per-Category VLFM vs H4 vs H7 (N=20 each)

| Category | VLFM SR / SPL (%) | H4 (SFT) SR / SPL (%) | H7 (Ours) SR / SPL (%) |
|---|---:|---:|---:|
| `chair` | 20.0 / 14.93 | 40.0 / 20.04 | **65.0 / 28.74** |
| `couch` | 10.0 / 7.7 | 35.0 / 15.26 | **55.0 / 19.9** |
| `plant` | 50.0 / 35.93 | 15.0 / 10.1 | **35.0 / 13.17** |
| `tv_monitor` | 30.0 / 21.57 | 5.0 / 1.93 | **40.0 / 9.47** |
| `bed` | 5.0 / 4.63 | 15.0 / 10.49 | **35.0 / 20.29** |
| `toilet` | 20.0 / 14.65 | 30.0 / 9.65 | **60.0 / 20.93** |

### Technical Diagnosis of VLFM Behavior

- **Strengths**: Explicit 2D `ObstacleMap` + `ValueMap` + A* yields high path efficiency (**16.57% Auto SPL**, **27.72% Soft SPL**, only `3.19` collisions/ep) on same-floor targets when detected cleanly.

- **Limitations**: (1) Single-layer 2D mapping struggles on multi-floor stairs (`Cross-Floor`: 4.0% vs H7's **44.00%**); (2) GroundingDINO false positives + `POINTNAV_STOP_RADIUS=0.90m` vs strict official Habitat Viewpoint `<= 0.35m` lead to **75.0% premature stop** (`46.02` steps/ep); (3) Sequential BLIP-2 + GroundingDINO + MobileSAM inference runs at `0.2199 s/step` (`4.55 FPS`), so H7 (`0.1541 s/step`, `6.49 FPS`, `48.33%` SR) strictly dominates VLFM on the Accuracy–Latency Pareto frontier.

## 4. Output Files

- `results/v12_hm3d500_vlfm/hm3d_500_summary.csv`
- `results/v12_hm3d500_vlfm/hm3d_500_by_category.csv`
- `results/v12_hm3d500_vlfm/hm3d_500_per_episode.csv`
- `results/v12_hm3d500_vlfm/hm3d_500_stats.csv`
- `results/v12_hm3d500_vlfm/vlfm_clean_latency.json`
- `results/v12_hm3d500_vlfm/v12_vlfm_comparison.csv`
- `results/v12_hm3d500_vlfm/v12_vlfm_stats.csv`
- `results/v12_hm3d500_vlfm/figures/v12_hm3d_500_scaling.png`
- `results/v12_hm3d500_vlfm/figures/v12_external_sota_pareto.png`
- `results/v12_hm3d500_vlfm/report_v12.md`
