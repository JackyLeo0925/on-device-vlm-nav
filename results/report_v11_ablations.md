# v11 Report: Core Mechanism Ablations, Replay Strategies, NLL vs. Ref-KL & 5-Seed Systemic Stability

## Part A: Online Step-DPO vs. Online SFT (DAgger) (`seed=42`, ReplicaCAD N=60)

| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `O7_online_dpo_r2` | Online Step-DPO + Replay + NLL (Ours) | **70.00%** | 45.77% | 78.33% | 50.30% | 1.62 | 11.28 | 11.67% |
| `S1_online_sft_cum` | Online SFT (DAgger) on R1 U R2 Replay (y_chosen only) | **61.67%** | 46.36% | 66.67% | 55.81% | 1.78 | 8.72 | 21.67% |
| `S2_online_sft_r2_noreplay` | Online SFT (DAgger) on R2-only (No Replay) | **25.00%** | 17.88% | 26.67% | 47.28% | 2.20 | 5.10 | 70.00% |
| `O7a_matched_steps` | Online Step-DPO on R2-only (No Replay, matched lr=1.5e-5) | **3.33%** | 3.33% | 5.00% | 29.20% | 3.89 | 0.62 | 96.67% |
| `O7a_r2_noreplay_v6` | Online Step-DPO on R2-only (No Replay, v6 lr=3e-5) | **21.67%** | 17.65% | 23.33% | 46.57% | 2.72 | 3.97 | 75.00% |

## Part B: Replay Strategy Ablation (Fixed 270 Pairs / 68 Steps, `seed=42`)

| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `O7_cum_failure_replay` | Cumulative Failure Replay (Full Ours, 270 pairs) | **70.00%** | 45.77% | 78.33% | 50.30% | 1.62 | 11.28 | 11.67% |
| `R1_random_replay` | R2 + 47 Random Offline Pairs (Non-Failure Replay) | **50.00%** | 39.21% | 55.00% | 52.30% | 2.25 | 11.03 | 31.67% |
| `R2_fp_only_replay` | R2 + 47 R1 FP_STOP Pairs Only | **53.33%** | 40.21% | 58.33% | 54.52% | 1.75 | 6.23 | 36.67% |
| `R3_fn_only_replay` | R2 + 33 R1 FN_STOP Pairs Only (No R1 FP_STOP) | **0.00%** | 0.00% | 0.00% | 14.50% | 4.80 | 0.17 | 100.00% |
| `R4_balanced_replay` | 1:1:1 Class-Balanced Replay (90 FP / 90 FN / 90 COLL) | **61.67%** | 41.87% | 66.67% | 52.50% | 1.86 | 10.48 | 18.33% |
| `O7a_no_replay_matched` | No Replay (R2-only, matched lr=1.5e-5) | **3.33%** | 3.33% | 5.00% | 29.20% | 3.89 | 0.62 | 96.67% |

## Part C: Chosen-Action NLL Coefficient Sweep & Reference-KL Regularization (`seed=42`)

| Group | Description | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A1_nll_0.00` | Pure DPO (lambda_NLL = 0.00) | **51.67%** | 28.11% | 86.67% | 30.26% | 2.62 | 15.97 | 3.33% |
| `N1_nll_0.01` | DPO + Chosen-Action NLL (lambda_NLL = 0.01) | **56.67%** | 37.92% | 71.67% | 41.67% | 2.66 | 15.07 | 10.00% |
| `N2_nll_0.05` | DPO + Chosen-Action NLL (lambda_NLL = 0.05) | **55.00%** | 37.28% | 70.00% | 43.76% | 2.29 | 15.57 | 15.00% |
| `O7_nll_0.10` | DPO + Chosen-Action NLL (lambda_NLL = 0.10, Ours) | **70.00%** | 45.77% | 78.33% | 50.30% | 1.62 | 11.28 | 11.67% |
| `N3_nll_0.20` | DPO + Chosen-Action NLL (lambda_NLL = 0.20) | **80.00%** | 51.21% | 81.67% | 55.69% | 1.17 | 6.72 | 10.00% |
| `N4_nll_0.50` | DPO + Chosen-Action NLL (lambda_NLL = 0.50) | **78.33%** | 53.29% | 83.33% | 56.75% | 1.16 | 5.95 | 11.67% |
| `K1_ref_kl_0.10` | DPO + Reference-KL Reg (lambda_KL = 0.10, no NLL) | **63.33%** | 41.74% | 75.00% | 45.13% | 2.31 | 14.85 | 8.33% |

## Part D: 5-Seed Systemic Stability (`seeds = 42, 123, 2026, 7, 999`)

| Arm | Auto SR (Mean ± Std) | Auto SPL (Mean ± Std) | Oracle SR (Mean ± Std) | PremStop (Mean ± Std) | Per-Seed Auto SR (%) |
|---|---:|---:|---:|---:|---|
| `O7_Full` | **73.00 ± 6.71%** | 49.04 ± 4.31% | 80.00 ± 5.27% | 10.33 ± 1.83% | `[70.0, 70.0, 65.0, 80.0, 80.0]` |
| `A1_NoNLL` | **59.33 ± 6.41%** | 35.26 ± 5.01% | 84.67 ± 2.74% | 2.67 ± 1.90% | `[51.7, 60.0, 55.0, 68.3, 61.7]` |
| `O7a_NoReplay` | **6.00 ± 2.53%** | 5.34 ± 1.86% | 7.67 ± 2.53% | 93.33 ± 3.54% | `[3.3, 3.3, 6.7, 8.3, 8.3]` |

- **Cross-Seed Paired Tests (N=5 seeds)**: `O7` vs `O7a` paired `t = 27.47` (`p = 0.000010`, Wilcoxon `p = 0.0625`); `O7` vs `A1` paired `t = 7.09` (`p = 0.002093`, Wilcoxon `p = 0.0625`).

## Part E: 100-Pair Privileged Counterfactual Label Quality Audit (`v11_label_quality_audit.json`)

- **Overall (N=100, `seed=42`)**: Strictly Clean = **80.0%**, Near-Boundary Ambiguous (`0.35–0.60m`) = **20.0%**, Hard Conflict / Invalid = **0.0%**.
  - `FN_STOP` (N=19): clean=17, boundary_ambiguous=2, conflict=0
  - `COLL_DETOUR` (N=57): clean=51, boundary_ambiguous=6, conflict=0
  - `FP_STOP` (N=24): clean=12, boundary_ambiguous=12, conflict=0
