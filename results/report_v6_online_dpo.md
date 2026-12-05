# v6 Report: Failure-Targeted Iterative Online Step-DPO for Coordinate-Free ObjectNav

## 1. Closed-Loop Online Failure Mining Statistics (`online_mining_stats.json`)
- **Round 1 (from `O4_sft_v5`, 180 Train / 30 Val rollouts)**:
  - Train closed-loop SR `37.22%`, Premature Stop `26.11%` → **`228` pairs**: `FP_STOP=47` (`20.61%`), `FN_STOP=33` (`14.47%`), `COLL_DETOUR=148` (`64.91%`).
  - Val (`52` pairs): `FP_STOP=12`, `FN_STOP=4`, `COLL_DETOUR=36`.
- **Round 2 (from `O6_online_dpo_r1`, 180 Train / 30 Val rollouts)**:
  - Train closed-loop SR rose to **`50.0%`**, Premature Stop dropped to **`11.67%`** → **`273` fresh pairs**: `FP_STOP=21` (`7.69%`), `FN_STOP=98` (`35.9%`), `COLL_DETOUR=154` (`56.41%`).
  - Val closed-loop SR rose from `26.67%` to **`66.67%`** (`Premature Stop = 6.67%`, `54` pairs).
  - **Cumulative Replay Stabilization (`R1 ∪ R2`)**: Because Round 1 slashed `FP_STOP` (`47 → 21`) while exposing `FN_STOP` (`33 → 98`), training Round 2 without Round-1 `FP_STOP` anchors (`O7a_noreplay`) induces stopping-boundary oscillation (`Premature Stop = 75.0%`, `Auto SR = 21.7%`). Aggregating cumulative `FP_STOP` anchors (`68` `FP_STOP` + `48` `FN_STOP` + `154` `COLL_DETOUR` = `270` Train pairs, validated on `106` `R1 ∪ R2` Val pairs) stabilizes Round 2 (`O7_online_dpo_r2`).

## 2. Main 4-Group Unseen ObjectNav Comparison (60 Fixed Episodes)

| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O4_sft_v5` | **31.7%** | **20.2%** | 35.0% | 43.9% | 2.71 | 9.07 | 36.7% | 0.123 | 7.28 |
| `O5_offline_dpo` | **45.0%** | **29.4%** | 50.0% | 44.5% | 2.44 | 7.70 | 28.3% | 0.172 | 7.09 |
| `O6_online_dpo_r1` | **56.7%** | **35.9%** | 65.0% | 39.8% | 2.85 | 18.10 | 13.3% | 0.172 | 7.09 |
| `O7_online_dpo_r2` | **70.0%** | **45.8%** | 78.3% | 50.3% | 1.62 | 11.28 | 11.7% | 0.144 | 7.09 |
| `O7a_r2_noreplay` *(ablation)* | 21.7% | 17.6% | 23.3% | 46.6% | 2.72 | 3.97 | 75.0% | 0.173 | 7.09 |

## 3. Per-Category Autonomous SR (%) (10 Unseen Episodes / Category)

| Category | `O4_sft_v5` | `O5_offline_dpo` | `O6_online_dpo_r1` | `O7_online_dpo_r2` |
|---|---:|---:|---:|---:|
| **Sofa** | 50.0% | 60.0% | 50.0% | 60.0% |
| **Chair** | 30.0% | 60.0% | 70.0% | 90.0% |
| **Table** | 30.0% | 40.0% | 80.0% | 90.0% |
| **TV Stand** | 10.0% | 10.0% | 50.0% | 70.0% |
| **Potted Plant** | 30.0% | 30.0% | 50.0% | 50.0% |
| **Refrigerator** | 40.0% | 70.0% | 40.0% | 60.0% |

## 4. Remaining Failure-Mode Breakdown for `O7_online_dpo_r2` (`18/60` Failed Episodes)
- **Premature Stop**: `7` episodes (`6` near-miss `DTG < 1.0m` just outside viewpoint boundary; `1` far `DTG >= 1.0m` visual confusion / behind-wall).
- **Missed Stop (`FN_STOP`)**: `4` episodes (reached success region `Oracle SR = 1`, but continued moving past target without outputting `0`).
- **Furniture / Corner Deadlock (`coll >= 30`, timeout)**: `7` episodes.
- **Long-Horizon Exploration Timeout (`coll < 30`)**: `0` episodes.
