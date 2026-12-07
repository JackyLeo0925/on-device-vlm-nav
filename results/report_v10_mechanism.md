# v10 Report: STOP Decision-Boundary Mechanism Proof & House-Level Statistical Strengthening

## Part A: Direct STOP Probability Measurement on Fixed Closed-Loop Probe States (N=720, 120/Bin)

| Model | P(STOP) `[0,0.35m]` ↑ | P(STOP) `(0.35,1m]` | P(STOP) `>2.0m` ↓ | Contrast Gap ↑ | ECE ↓ | Brier ↓ | Probe P / R / F1 (%) | Rollout-60 P / R / F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `O4_sft_v5` | **0.4511** | 0.1902 | **0.0055** | +0.4456 | 0.1010 | 0.1105 | 70.4 / 47.5 / **56.7** | 46.3 / 90.5 / **61.3** |
| `O5_offline_dpo` | **0.4468** | 0.1688 | **0.0030** | +0.4438 | 0.1137 | 0.1147 | 71.4 / 45.8 / **55.8** | 61.4 / 90.0 / **73.0** |
| `O6_online_dpo_r1` | **0.2650** | 0.1030 | **0.0698** | +0.1952 | 0.0605 | 0.1083 | 82.9 / 28.3 / **42.2** | 81.0 / 87.2 / **84.0** |
| `O7_online_dpo_r2` | **0.2370** | 0.0948 | **0.0735** | +0.1636 | 0.0638 | 0.1119 | 82.9 / 28.3 / **42.2** | 85.7 / 89.4 / **87.5** |
| `O7a_r2_noreplay` | **0.5039** | 0.2904 | **0.1695** | +0.3344 | 0.0828 | 0.1039 | 51.8 / 59.2 / **55.2** | 22.4 / 92.9 / **36.1** |
| `A1_no_nll_anchor` | **0.1411** | 0.0406 | **0.0360** | +0.1051 | 0.1135 | 0.1294 | 100.0 / 12.5 / **22.2** | 93.9 / 59.6 / **72.9** |

## Part B: House-Level Cluster Bootstrap (35 Real HM3D Houses, 10,000 Resamples) & Robustness

### B1. Episode-Level vs. House-Level Cluster 95% CI

| Group | Auto SR | Episode 95% CI | House-Cluster 95% CI | Auto SPL | Episode SPL CI | House-Cluster SPL CI |
|---|---:|---:|---:|---:|---:|---:|
| `B1_vlmnav_7b` | **7.5%** | [3.3, 12.5] | **[2.7, 12.9]** | 3.4% | [1.3, 6.0] | [1.3, 5.9] |
| `B2_frontier_owlv2` | **10.8%** | [5.8, 16.7] | **[5.5, 16.7]** | 7.1% | [3.4, 11.2] | [3.3, 11.4] |
| `H4_sft_v5_250` | **23.3%** | [15.8, 30.8] | **[16.5, 30.6]** | 11.2% | [7.2, 15.8] | [7.4, 15.4] |
| `H5_offline_dpo_250` | **23.3%** | [15.8, 30.8] | **[17.0, 29.6]** | 10.1% | [6.2, 14.5] | [6.8, 13.6] |
| `H7_online_dpo_r2_250` | **48.3%** | [39.2, 57.5] | **[39.8, 56.6]** | 18.8% | [14.4, 23.4] | [14.8, 22.7] |

### B2. Per-House Win / Tie / Loss (35 Houses) & LOHO Robustness (`H7` LOHO Range: **`[46.09%, 49.57%]`**)

| Comparison | Houses Win / Tie / Loss | Mean House Δ SR (pp) | Paired Wilcoxon `p` |
|---|---:|---:|---:|
| `H7` vs `H4_sft_v5_250` | **18 / 17 / 0** | +22.48 | **0.000008** |
| `H7` vs `H5_offline_dpo_250` | **19 / 15 / 1** | +22.90 | **0.000006** |
| `H7` vs `B1_vlmnav_7b` | **26 / 9 / 0** | +36.67 | **0.000000** |
| `H7` vs `B2_frontier_owlv2` | **25 / 9 / 1** | +33.48 | **0.000000** |

### B3. Holm-Bonferroni Multiple-Comparison Correction & Effect Size (Cohen's `h`)

| Family | Benchmark | Subset | Comparison | Δ SR (pp) | Cohen's `h` | `p_raw` | `p_holm` | Sig (`<0.05`) |
|---|---|---|---|---:|---:|---:|---:|---|
| Primary_Confirmatory | HM3D-v2 (250-step) | Overall | H7 vs H4 (SFT) | +25.0 | +0.529 | 0.000003 | **0.000012** | True |
| Primary_Confirmatory | HM3D-v2 (250-step) | Overall | H7 vs H5 (Offline DPO) | +25.0 | +0.529 | 0.000003 | **0.000012** | True |
| Primary_Confirmatory | HM3D-v2 (250-step) | Overall | H7 vs B1 (VLMnav-7B) | +40.8 | +0.983 | 0.000000 | **0.000000** | True |
| Primary_Confirmatory | HM3D-v2 (250-step) | Overall | H7 vs B2 (Frontier-OWLv2) | +37.5 | +0.867 | 0.000000 | **0.000000** | True |
| Primary_Confirmatory | ReplicaCAD (N=60) | Overall | O7 vs O4 (SFT) | +38.3 | +0.787 | 0.000034 | **0.000068** | True |
| Primary_Confirmatory | ReplicaCAD (N=60) | Overall | O7 vs O5 (Offline DPO) | +25.0 | +0.512 | 0.004077 | **0.004077** | True |
| Primary_Confirmatory | ReplicaCAD (N=60) | Overall | O7 vs O7a (No Replay) | +48.3 | +1.014 | 0.000000 | **0.000000** | True |
| Secondary_Ablation | ReplicaCAD (N=60) | Overall | O7 vs A1 (No NLL Anchor) | +18.3 | +0.378 | 0.043285 | **0.070312** | False |
| Secondary_Ablation | HM3D-v2 (250-step) | Open-Vocab (2) | H7 vs H4 (SFT) | +25.0 | +0.532 | 0.012939 | **0.064695** | False |
| Secondary_Ablation | HM3D-v2 (250-step) | Open-Vocab (2) | H7 vs H5 (Offline DPO) | +22.5 | +0.474 | 0.035156 | **0.070312** | False |
| Secondary_Ablation | HM3D-v2 (250-step) | Open-Vocab (2) | H7 vs B1 (VLMnav-7B) | +35.0 | +0.798 | 0.000519 | **0.004152** | True |
| Secondary_Ablation | HM3D-v2 (250-step) | Open-Vocab (2) | H7 vs B2 (Frontier-OWLv2) | +37.5 | +0.877 | 0.000275 | **0.002475** | True |
| Secondary_Ablation | HM3D-v2 (250-step) | Cross-Floor | H7 vs H4 (SFT) | +28.0 | +0.627 | 0.015625 | **0.064695** | False |
| Secondary_Ablation | HM3D-v2 (250-step) | Cross-Floor | H7 vs H5 (Offline DPO) | +28.0 | +0.627 | 0.015625 | **0.064695** | False |
| Secondary_Ablation | HM3D-v2 (250-step) | Cross-Floor | H7 vs B1 (VLMnav-7B) | +44.0 | +1.450 | 0.000977 | **0.006839** | True |
| Secondary_Ablation | HM3D-v2 (250-step) | Cross-Floor | H7 vs B2 (Frontier-OWLv2) | +40.0 | +1.048 | 0.001953 | **0.011718** | True |
