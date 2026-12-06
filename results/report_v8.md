# v8 Report: Reviewer-Grade Strengthening (HM3D-v2 250-Step + 'TV' Alignment, Loss Ablations & 3-Seed Reproducibility)

## Part A: HM3D-v2 Real 3D Scans (`max_steps=250` + `'TV'` Prompt Alignment, N=120)

### A1. Subset Summary (Overall / In-Taxonomy / Open-Vocab / Same-Floor / Cross-Floor)

| Subset | Group | N | Auto SR | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop | Steps/ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | `H4_sft_v5_250` | 120 | **23.3%** | **11.2%** | 30.0% | 19.6% | 5.25 | 17.68 | 25.0% | 148.3 |
| Overall | `H5_offline_dpo_250` | 120 | **23.3%** | **10.1%** | 30.8% | 18.1% | 5.32 | 9.96 | 20.8% | 159.0 |
| Overall | `H7_online_dpo_r2_250` | 120 | **48.3%** | **18.8%** | 58.3% | 20.7% | 3.56 | 15.02 | 21.7% | 114.6 |
| In-Taxonomy (4) | `H4_sft_v5_250` | 80 | **23.8%** | **11.8%** | 33.8% | 19.7% | 5.32 | 19.49 | 20.0% | 155.7 |
| In-Taxonomy (4) | `H5_offline_dpo_250` | 80 | **22.5%** | **9.5%** | 33.8% | 16.6% | 5.42 | 14.93 | 13.8% | 174.4 |
| In-Taxonomy (4) | `H7_online_dpo_r2_250` | 80 | **48.8%** | **17.8%** | 61.2% | 19.6% | 3.31 | 19.99 | 18.8% | 120.0 |
| Open-Vocab (2) | `H4_sft_v5_250` | 40 | **22.5%** | **10.1%** | 22.5% | 19.4% | 5.10 | 14.07 | 35.0% | 133.4 |
| Open-Vocab (2) | `H5_offline_dpo_250` | 40 | **25.0%** | **11.4%** | 25.0% | 21.1% | 5.14 | 0.03 | 35.0% | 128.2 |
| Open-Vocab (2) | `H7_online_dpo_r2_250` | 40 | **47.5%** | **20.6%** | 52.5% | 22.9% | 4.06 | 5.08 | 27.5% | 103.6 |
| Same-Floor | `H4_sft_v5_250` | 95 | **25.3%** | **12.4%** | 30.5% | 20.1% | 4.95 | 15.93 | 24.2% | 144.2 |
| Same-Floor | `H5_offline_dpo_250` | 95 | **25.3%** | **11.5%** | 31.6% | 18.3% | 5.05 | 12.56 | 17.9% | 158.5 |
| Same-Floor | `H7_online_dpo_r2_250` | 95 | **49.5%** | **19.6%** | 59.0% | 20.9% | 3.41 | 14.68 | 20.0% | 111.9 |
| Cross-Floor | `H4_sft_v5_250` | 25 | **16.0%** | **6.9%** | 28.0% | 17.8% | 6.36 | 24.36 | 28.0% | 163.9 |
| Cross-Floor | `H5_offline_dpo_250` | 25 | **16.0%** | **4.8%** | 28.0% | 17.1% | 6.35 | 0.08 | 32.0% | 161.0 |
| Cross-Floor | `H7_online_dpo_r2_250` | 25 | **44.0%** | **15.5%** | 56.0% | 20.0% | 4.14 | 16.28 | 28.0% | 124.6 |

### A2. Step-Budget Scaling Curve (`max_steps = 80 → 150 → 250`, with `'TV'` Alignment)

| Group | Auto SR @80 | Auto SR @150 | Auto SR @250 | Oracle SR @80 | Oracle SR @150 | Oracle SR @250 |
|---|---:|---:|---:|---:|---:|---:|
| `H4_sft_v5_250` | 19.2% | 22.5% | **23.3%** | 25.0% | 28.3% | **30.0%** |
| `H5_offline_dpo_250` | 17.5% | 22.5% | **23.3%** | 24.2% | 30.8% | **30.8%** |
| `H7_online_dpo_r2_250` | 35.8% | 45.0% | **48.3%** | 48.3% | 55.0% | **58.3%** |

### A3. Per-Category Auto SR (%) — v7 (80 steps, `'TV stand'`) vs. v8 (250 steps, `'TV'`)

| Category | Split | `H4` v7→v8 | `H5` v7→v8 | **`H7` v7→v8 (Oracle@250)** |
|---|---|---:|---:|---:|
| **chair** | In-Taxonomy | 35.0% → 40.0% | 40.0% → 45.0% | **60.0% → 65.0%** (80.0%) |
| **couch** | In-Taxonomy | 30.0% → 35.0% | 20.0% → 30.0% | **45.0% → 55.0%** (55.0%) |
| **plant** | In-Taxonomy | 15.0% → 15.0% | 10.0% → 10.0% | **25.0% → 35.0%** (60.0%) |
| **tv_monitor** | In-Taxonomy | 5.0% → 5.0% | 0.0% → 5.0% | **10.0% → 40.0%** (50.0%) |
| **bed** | Open-Vocab | 15.0% → 15.0% | 10.0% → 15.0% | **35.0% → 35.0%** (45.0%) |
| **toilet** | Open-Vocab | 15.0% → 30.0% | 20.0% → 35.0% | **35.0% → 60.0%** (60.0%) |

## Part B: Loss & Replay Component Ablation (ReplicaCAD, N=60)

| Variant | Configuration | Auto SR | Δ vs Full | Auto SPL | Oracle SR | Soft-SPL | Final DTG (m) | Coll/ep | PremStop |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `O7_online_dpo_r2 (Full Ours)` | Replay + NLL Anchor (0.1) + Failure Weights | **70.00%** | +0.00 pp | 45.77% | 78.33% | 50.30% | 1.62 | 11.28 | 11.67% |
| `A2_uniform_weights (w/o Weighting)` | Replay + NLL Anchor (0.1), Uniform w=1.0 | **68.33%** | -1.67 pp | 44.90% | 76.67% | 49.68% | 1.77 | 10.93 | 11.67% |
| `A1_no_nll_anchor (w/o NLL Anchor)` | Replay + Failure Weights, nll_coef=0.0 | **51.67%** | -18.33 pp | 28.11% | 86.67% | 30.26% | 2.62 | 15.97 | 3.33% |
| `O7a_r2_noreplay (w/o Replay)` | NLL Anchor (0.1) + Failure Weights, No R1 Replay | **21.67%** | -48.33 pp | 17.65% | 23.33% | 46.57% | 2.72 | 3.97 | 75.00% |

## Part C: 3-Seed Reproducibility (`seed = 42, 123, 2026`, ReplicaCAD, N=60)

| Run | Seed | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | PremStop (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `O7_seed42` | 42 | 70.00 | 45.77 | 78.33 | 50.30 | 1.62 | 11.28 | 11.67 |
| `O7_seed123` | 123 | 70.00 | 45.27 | 75.00 | 50.85 | 1.83 | 10.72 | 11.67 |
| `O7_seed2026` | 2026 | 65.00 | 47.06 | 76.67 | 53.78 | 1.64 | 11.27 | 11.67 |
| `Mean` | - | 68.33 | 46.03 | 76.67 | 51.64 | 1.70 | 11.09 | 11.67 |
| `Std (ddof=1)` | - | 2.89 | 0.92 | 1.67 | 1.87 | 0.12 | 0.32 | 0.00 |

## Part D: Statistical Significance, Strict Viewpoint Audit & Matched-Step Verification

### D1. Matched-Step No-Replay Control (`O7a_matched_steps`)
Training `O7a` on R2-only pairs (no R1 replay) with the **exact same learning rate (`1.5e-5`) and matched gradient budget (`opt_step=64/69`, matching `O7`'s `68` updates)** drives catastrophic over-stopping even further: **`Auto SR = 3.33%` (2/60)**, **`Auto SPL = 3.33%`**, **`Premature Stop = 96.67%` (58/60)**, `Steps/ep = 8.05`. This confirms that `O7a`'s collapse (`21.67%` at step 20 → `3.33%` at step 64) stems from missing Round-1 `FP_STOP` replay anchors rather than insufficient training steps.

### D2. HM3D-v2 Strict Official Viewpoint Audit (`v8_strict_audit.json`)
Auditing all 120 episodes in `hm3d_v8_250_per_episode.csv` confirms **0 fallback-only successes** across all 3 evaluated models:
- `H4_sft_v5_250`: `28/120 (23.33%)` reported → **`28/120 (23.33%)`** strictly within official viewpoint `DTG ≤ 0.35m` (`0` fallback-only)
- `H5_offline_dpo_250`: `28/120 (23.33%)` reported → **`28/120 (23.33%)`** strictly within official viewpoint `DTG ≤ 0.35m` (`0` fallback-only)
- `H7_online_dpo_r2_250`: `58/120 (48.33%)` reported → **`58/120 (48.33%)`** strictly within official viewpoint `DTG ≤ 0.35m` (`0` fallback-only; `52/120 = 43.33%` within `DTG ≤ 0.25m`)

### D3. 95% Bootstrap CIs (10,000 Resamples, `seed=42`) & Exact Two-Sided McNemar Tests (`v8_statistical_tests.csv`)

| Benchmark | Subset | Comparison | A SR (%) [95% CI] | B SR (%) [95% CI] | Discordant (`n10 / n01`) | McNemar Exact `p` |
|---|---|---|---:|---:|---:|---:|
| ReplicaCAD (N=60) | Overall | `O7` vs `O4` (SFT) | 70.0 [58.3, 81.7] | 31.7 [20.0, 43.3] | 27 / 4 | **0.000034** |
| ReplicaCAD (N=60) | Overall | `O7` vs `O5` (Offline DPO) | 70.0 [58.3, 81.7] | 45.0 [31.7, 56.7] | 20 / 5 | **0.004077** |
| ReplicaCAD (N=60) | Overall | `O7` vs `O7a` (No Replay) | 70.0 [58.3, 81.7] | 21.7 [11.7, 31.7] | 29 / 0 | **< 0.000001** |
| ReplicaCAD (N=60) | Overall | `O7` vs `A1` (No NLL Anchor) | 70.0 [58.3, 81.7] | 51.7 [38.3, 63.3] | 18 / 7 | **0.043285** |
| HM3D-v2 250-step (N=120) | Overall | `H7` vs `H4` (SFT) | 48.3 [39.2, 57.5] | 23.3 [15.8, 30.8] | 36 / 6 | **0.000003** |
| HM3D-v2 250-step (N=120) | Overall | `H7` vs `H5` (Offline DPO) | 48.3 [39.2, 57.5] | 23.3 [15.8, 30.8] | 36 / 6 | **0.000003** |
| HM3D-v2 250-step (N=80) | In-Taxonomy (4) | `H7` vs `H4` / `H5` | 48.8 [37.5, 60.0] | 23.8 / 22.5 | 24/4 / 24/3 | **0.000180 / 0.000049** |
| HM3D-v2 250-step (N=40) | Open-Vocab (2) | `H7` vs `H4` / `H5` | 47.5 [32.5, 62.5] | 22.5 / 25.0 | 12/2 / 12/3 | **0.012939 / 0.035156** |
| HM3D-v2 250-step (N=25) | Cross-Floor | `H7` vs `H4` / `H5` | 44.0 [24.0, 64.0] | 16.0 / 16.0 | 7/0 / 7/0 | **0.015625 / 0.015625** |

