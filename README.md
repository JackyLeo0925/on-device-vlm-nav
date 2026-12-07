# On-Device VLM Embodied Navigation: Sensor-Grounded Harness & Failure-Targeted Iterative Online Step-DPO

![Python](https://img.shields.io/badge/Python-3.9-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-bf16%20%2B%20PEFT-ee4c2c.svg)
![Habitat-Sim](https://img.shields.io/badge/Simulator-Habitat--Sim-2ca02c.svg)
![Backbone](https://img.shields.io/badge/VLM-Qwen2.5--VL--3B%20%2F%207B-6f42c1.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A closed-loop indoor visual navigation framework in **Habitat-Sim** built around a **sensor-grounded discrete-action VLM agent** (`Qwen2.5-VL-3B`) following a **Privileged-Training, Sensor-Only-Deployment** paradigm under strict scene-disjoint ReplicaCAD splits (`45` Train / `15` Val / `30` Unseen Test), **strict zero-shot transfer to real 3D-scanned HM3D-v2 houses** (`120` official episodes across `35` real houses), and autonomous stopping without oracle arrival cues. During training, simulator navmesh counterfactuals (`ShortestPathFollower`) are used solely to mine closed-loop failure pairs; at deployment, the agent operates strictly from first-person RGB-D and ego-odometry (`LocalObstacleMemory` + 0.5m `FrontierMemory`) with zero goal coordinates and zero map priors. Combining this harness with **Failure-Targeted Iterative Online Step-DPO and Cumulative Failure Replay**, a merged **3B** policy (`7.08–7.09 GB` VRAM, `~6.5 Hz`) improves **coordinate-free Semantic ObjectNav Autonomous SR** on ReplicaCAD from **`0.0%` (zero-shot 3B/7B) → `31.7%` (SFT) → `70.0%` (Iterative Online Step-DPO R2; `68.33 ± 2.89%` across 3 seeds)**, and transfers strictly zero-shot to real HM3D-v2 scans at **`35.0%` Auto SR (`max_steps=80`) → `48.3%` Auto SR (`max_steps=250`, `>2×` SFT and offline DPO's `23.3%`, McNemar `p = 3.1e-6`)** — including **`47.5%` Auto SR on never-seen open-vocabulary classes (`bed`, `toilet`)** and **`44.0%` Auto SR across multi-floor staircases**.

![v6 Iterative Online Step-DPO Progression](assets/figures/v6_iterative_progression.png)

## Headline Takeaways
- **Breaking the Zero-Coordinate Bottleneck on a 3B Budget**: When GPS/PointGoal coordinates are removed, pure geometric frontier exploration drops from `81.1%` (PointGoal) to `15.0%` (ObjectNav), and zero-shot VLMs (`3B` and `7B`) stall at `0.0%` Autonomous SR. Two rounds of Failure-Targeted Iterative Online Step-DPO raise a merged 3B model (`7.09 GB` VRAM) to **`70.0%` Auto SR** (`95% CI [58.3%, 81.7%]`, `45.8%` Auto SPL, `78.3%` Oracle SR; **`68.33 ± 2.89%` Auto SR / `46.03 ± 0.92%` SPL across 3 random seeds**), significantly outperforming SFT (`31.7%`, `p = 3.4e-5`) and matched offline DPO (`45.0%`, `p = 0.0041`).
- **Strict Zero-Shot Transfer to Real 3D Scans & External Baselines (HM3D-v2, `N=120`)**: Evaluated without fine-tuning or HM3D-specific modifications across `35` real multi-room/multi-floor HM3D houses, `H7_online_dpo_r2` achieves **`35.0%` Auto SR** at `max_steps=80` and scales to **`48.3%` Auto SR (`95% CI [39.2%, 57.5%]`, `18.8%` SPL, `58.3%` Oracle SR)** at `max_steps=250` with natural `"TV"` prompt alignment — more than **2×** SFT (`23.3%`, `p = 3.1e-6`) and offline DPO (`23.3%`, `p = 3.1e-6`), **`6.4×`** zero-shot **VLMnav-7B** (`7.5%`, `15.57 GB`, `p < 1e-10`), and **`4.5×`** modular **Frontier + OWLv2** (`10.8%`, `0.92 GB`, `p < 1e-10`), with **0 fallback-only successes** under strict official Habitat viewpoint verification (`58/58` within `DTG ≤ 0.35m`). On never-seen open-vocabulary classes (`bed`, `toilet`) it reaches **`47.5%` Auto SR** (`p ≤ 0.035`), and on 25 cross-floor staircase episodes it reaches **`44.0%` Auto SR** (`p ≤ 0.016`).
- **Symmetric Mechanism Ablations (Over-Stopping vs. Under-Stopping Collapse)**: Removing Cumulative Failure Replay causes severe over-stopping catastrophic forgetting (`O7a`: `21.7%` Auto SR, `75.0%` PremStop, `p < 1e-8`; and **`3.3%` Auto SR / `96.7%` PremStop** when trained for the exact matched 64–68 gradient budget `O7a_matched_steps`). Conversely, removing the `0.1 × L_SFT` NLL anchor (`A1`) triggers DPO likelihood displacement and under-stopping collapse (`51.7%` Auto SR, `-18.3 pp`, `p = 0.043`, despite `86.7%` Oracle SR). Removing failure-type weighting (`A2`) yields a smaller `-1.7 pp` drop (`68.3%`).
- **Direct Mechanism Proof & House-Level Statistical Rigor (`v10`)**: Probing exact $P(\text{STOP}\mid x)$ across **720 stratified fixed closed-loop states** (`6` distance bins × `120` states) directly confirms bidirectional instability: removing Replay (`O7a`) shifts $P(\text{STOP})$ upward across all non-goal distances (`2.4×` at `>2.0m`: `0.070 → 0.170`), whereas removing the NLL anchor (`A1`) collapses true-stop $P(\text{STOP})$ by `-46.8%` (`0.265 → 0.141`, Probe Recall `12.5%`); Full `O7` achieves the best reliability calibration (`ECE = 0.0638` vs. SFT `0.1010`) and highest closed-loop STOP F1 (`87.5%`). Across all **35 real HM3D houses**, `H7`'s House-Level Cluster 95% CI is **`[39.8%, 56.6%]`** (non-overlapping with every baseline), LOHO robustness spans **`[46.09%, 49.57%]`**, per-house Win/Tie/Loss is **`18/17/0`** vs. SFT (`Wilcoxon p = 8e-6`) and **`26/9/0`** vs. VLMnav-7B (`p < 1e-6`), and **7/7 Primary Confirmatory tests** pass Holm-Bonferroni correction (`p_holm ≤ 0.0041`, Cohen's `h = 0.51–1.01`).
- **5-Seed Systemic Stability & Deep Mechanism Ablations (`v11`)**: Across **5 random seeds** (`42, 123, 2026, 7, 999`), Full `O7` averages **`73.00 ± 6.71%` Auto SR** (`49.04 ± 4.31%` SPL, `10.33 ± 1.83%` PremStop), systematically outperforming `A1` w/o Chosen-Action NLL (`59.33 ± 6.41%`, `2.67%` PremStop, paired `t = 7.09, p = 0.0021`) and `O7a` w/o Replay (`6.00 ± 2.53%`, `93.33%` PremStop, paired `t = 27.47, p = 1.0e-5`). On identical `R1 ∪ R2` data, contrastive Online Step-DPO beats pure **Online SFT (DAgger)** (`70.0%` vs. `61.7%`, halving PremStop `21.7% → 11.7%`), beats **Reference-KL regularization** (`70.0%` at `λ_NLL=0.1` and **`80.0%`** at `λ_NLL=0.2` vs. `63.3%` Ref-KL), and beats all alternative 270-pair replay policies (`0.0%` FN-only, `50.0%` random offline, `53.3%` FP-only, `61.7%` 1:1:1 balanced).
- **Single-GPU Training & Merged Deployment**: Pre-computing reference log-probabilities allows DPO training on a single GPU at **`8.09 GB` peak VRAM**, and merging adapters via `merge_and_unload()` eliminates PEFT runtime overhead (**`0.154 s/step` / `6.5 Hz` standalone on HM3D** at **`7.08 GB` VRAM** — `53.3%` less memory than 7B's `15.59 GB`).

---

## Part 1: Coordinate-Free Semantic ObjectNav (`v5` + `v6`)

### Protocol & Fairness Constraints
- **Zero Goal Coordinates & No Oracle Arrival Cues**: No model receives goal distance, goal bearing, or ground-truth map information. Inputs are strictly first-person RGB-D (`1.15m` height, `-15°` pitch, `512×512`, `90°` HFOV), target category name, and pure self-odometry local memory (`src/harness.py` + `src/frontier_memory.py`).
- **Scene-Disjoint Benchmark (`60` Fixed Unseen Episodes)**: Reuses the exact `seed=42` ReplicaCAD apartment split (`45` Train / `15` Val / `30` Unseen Test; `0` scene overlap verified across all Train/Val SFT and Online DPO preference files). Evaluates 6 furniture categories (`10` episodes/category, `DTG ∈ [3.58m, 11.40m]`, `max_steps=80`, greedy decoding `do_sample=False`, Habitat 1.0m 3D AABB exterior navigable viewpoint success region).
- **Stage 2 & Online Mining Transparency**: `v5` SFT (`O4`) uses `150` clean Train trajectories (`51` from `7B+Harness` [`34.0%`] + `99` `ShortestPathFollower` [`66.0%`] projected onto the same 6-action visual harness). `v6` mines closed-loop failures on Train (`180` rollouts/round): Round 1 (`228` pairs: `47 FP_STOP`, `33 FN_STOP`, `148 COLL_DETOUR`); Round 2 (`273` fresh pairs: `21 FP_STOP`, `98 FN_STOP`, `154 COLL_DETOUR`, aggregated with Round-1 `FP_STOP` anchors into `270` replay pairs).

### 9-Group Unseen ObjectNav Benchmark (60 Fixed Episodes)

| Group | Method | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O0_frontier_geom` | Geometric frontier baseline (no VLM) | 15.0 | 8.8 | 21.7 | 16.9 | 14.5 | 5.21 | **2.23** | 85.0 | 0.002 | 0.00 |
| `O1_3B_free` | Zero-shot 3B (no harness) | 0.0 | 0.0 | 8.3 | 7.4 | 9.9 | 5.46 | 76.90 | 0.0 | 0.145 | 7.07 |
| `O2_3B_harness` | Zero-shot 3B + Harness + Frontier | 0.0 | 0.0 | 70.0 | 33.8 | 6.7 | 3.87 | 17.87 | 0.0 | 0.144 | 7.09 |
| `O3_7B_harness` | Zero-shot 7B + Harness + Frontier | 0.0 | 0.0 | 35.0 | 24.0 | 11.6 | 4.63 | 13.52 | 1.7 | 0.178 | 15.59 |
| `O4_sft_v5` | 3B + Harness + SFT LoRA (merged) | 31.7 | 20.2 | 35.0 | 24.1 | 43.9 | 2.71 | 9.07 | 36.7 | **0.123** | 7.28 |
| `O5_offline_dpo` | Matched offline DPO control (merged) | 45.0 | 29.4 | 50.0 | 34.6 | 44.5 | 2.44 | 7.70 | 28.3 | 0.172* | 7.09 |
| `O6_online_dpo_r1` | Online Step-DPO Round 1 (merged) | 56.7 | 35.9 | 65.0 | 46.7 | 39.8 | 2.85 | 18.10 | 13.3 | 0.172* | 7.09 |
| `O7a_r2_noreplay` | *Ablation: R2 without replay (merged)* | 21.7 | 17.6 | 23.3 | 19.2 | 46.6 | 2.72 | 3.97 | 75.0 | 0.173* | 7.09 |
| **`O7_online_dpo_r2`** | **Online Step-DPO R2 + Replay (merged)** | **70.0** | **45.8** | **78.3** | **60.4** | **50.3** | **1.62** | 11.28 | **11.7** | 0.144* | **7.09** |

> *Latency & VRAM Note*: All fine-tuned models (`O4`–`O7`) are evaluated after `merge_and_unload()`. `O5`–`O7` were evaluated in 6-scene subprocess chunks (with concurrent dual-GPU training/evaluation during `O5`/`O6`), introducing periodic CUDA warmup and CPU rendering contention compared to single-process `O4` (`0.123 s/step`). `O7` achieves a median of **`1` collision/episode** (`20/60` zero-collision episodes), while `10/60` long-tail corner-deadlock episodes account for `87%` of mean collisions (`11.28/ep`).

### Per-Category Autonomous SR (%) Across 6 Furniture Classes (10 Episodes / Class)

| Category | `O0` Geom | `O1`–`O3` Zero-Shot | `O4` SFT | `O5` Offline DPO | `O6` Online R1 | **`O7` Online R2** |
|---|---:|---:|---:|---:|---:|---:|
| **Sofa** | 10.0 | 0.0 | 50.0 | 60.0 | 50.0 | **60.0** |
| **Chair** | 20.0 | 0.0 | 30.0 | 60.0 | 70.0 | **90.0** |
| **Table** | 20.0 | 0.0 | 30.0 | 40.0 | 80.0 | **90.0** |
| **TV Stand** | 0.0 | 0.0 | 10.0 | 10.0 | 50.0 | **70.0** |
| **Potted Plant** | 20.0 | 0.0 | 30.0 | 30.0 | 50.0 | **50.0** |
| **Refrigerator** | 20.0 | 0.0 | 40.0 | **70.0** | 40.0 | 60.0 |

![Per-Category ObjectNav Gain](assets/figures/v6_category_gain.png)
![ObjectNav Qualitative Rollout](assets/figures/objectnav_qualitative_v5.png)

### Component Ablations, 3-Seed Reproducibility & Statistical Significance (`v8`)

#### Loss & Replay Component Ablation (ReplicaCAD, N=60)

| Variant | Configuration | Auto SR (%) | Δ vs Full | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | PremStop (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`O7_online_dpo_r2` (Full Ours)** | Replay + NLL (0.1) + Failure Weights | **70.0** | +0.0 pp | **45.8** | 78.3 | **50.3** | **1.62** | 11.7 |
| `A2_uniform_weights` (w/o Weighting) | Replay + NLL (0.1), Uniform `w=1.0` | 68.3 | -1.7 pp | 44.9 | 76.7 | 49.7 | 1.77 | 11.7 |
| `A1_no_nll_anchor` (w/o NLL Anchor) | Replay + Weights, `nll_coef=0.0` | 51.7 | **-18.3 pp** | 28.1 | **86.7** | 30.3 | 2.62 | 3.3 *(under-stop)* |
| `O7a_r2_noreplay` (w/o Replay) | NLL (0.1) + Weights, No R1 Replay | 21.7 | **-48.3 pp** | 17.6 | 23.3 | 46.6 | 2.72 | **75.0** *(over-stop)* |
| *`O7a_matched_steps` (Control)* | *No R1 Replay, matched `lr=1.5e-5` & 64/69 steps* | *3.3* | *-66.7 pp* | *3.3* | *5.0* | *29.2* | *3.89* | *96.7 (over-stop)* |

#### 3-Seed Reproducibility (`seed = 42, 123, 2026`, ReplicaCAD, N=60)

| Run | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | PremStop (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O7_seed42` / `O7_seed123` / `O7_seed2026` | 70.0 / 70.0 / 65.0 | 45.8 / 45.3 / 47.1 | 78.3 / 75.0 / 76.7 | 50.3 / 50.9 / 53.8 | 1.62 / 1.83 / 1.64 | 11.28 / 10.72 / 11.27 | 11.7 / 11.7 / 11.7 |
| **`Mean ± Std`** | **`68.33 ± 2.89`** | **`46.03 ± 0.92`** | **`76.67 ± 1.67`** | **`51.64 ± 1.87`** | **`1.70 ± 0.12`** | **`11.09 ± 0.32`** | **`11.67 ± 0.00`** |

![v8 Ablation and 3-Seed Reproducibility](assets/figures/v8_ablation_and_multiseed.png)

---

## Part 2: Zero-Shot Cross-Dataset Transfer to Real 3D Scans (ReplicaCAD → HM3D-v2, `v7` + `v8`)

To verify that Online Step-DPO + Cumulative Failure Replay learns generalizable visual navigation rather than overfitting to synthetic ReplicaCAD apartments, we evaluate the **exact ReplicaCAD-trained merged weights (`H4`/`H5`/`H7a`/`H7`) strictly zero-shot** — with zero fine-tuning and zero HM3D-specific modifications — on **120 fixed episodes** sampled deterministically (`seed=42`) from the official `objectnav_hm3d_v2` validation split across **35 real 3D-scanned HM3D houses** (`600` rollouts total):
- **In-Taxonomy Overlapping 4 Classes (`80` episodes)**: `chair`→`chair`, `couch`→`sofa`, `plant`→`potted plant`, `tv_monitor`→`TV stand` (`20`/class).
- **Open-Vocab Never-Seen 2 Classes (`40` episodes)**: `bed` and `toilet` (`20`/class; never present in ReplicaCAD training or DPO mining).
- **Multi-Floor Split**: `95` same-floor episodes + `25` cross-floor episodes (`|Δy| > 1.2m`; zero staircases in ReplicaCAD training).

### 5-Group Zero-Shot HM3D-v2 Summary (120 Episodes × 5 Groups = 600 Rollouts)

| Subset | Group | N | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Soft-SPL (%) | Final DTG (m) | Coll/ep | PremStop (%) | Clean Lat (s) | VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | `H0_frontier_geom` | 120 | 5.8 | 3.2 | 9.2 | 10.6 | 6.45 | 1.27 | 94.2 | 0.003 | 0.00 |
| **Overall** | `H4_sft_v5` | 120 | 19.2 | 10.5 | 25.8 | 20.2 | 5.17 | 3.49 | 22.5 | **0.144** | **7.08** |
| **Overall** | `H5_offline_dpo` | 120 | 16.7 | 8.6 | 25.0 | 18.4 | 5.63 | 2.98 | 20.0 | 0.156 | 7.08 |
| **Overall** | `H7a_r2_noreplay` | 120 | 15.8 | 8.7 | 20.8 | 20.5 | 5.18 | 1.51 | 74.2 | 0.176 | 7.09 |
| **Overall** | **`H7_online_dpo_r2`** | 120 | **35.0** | **16.7** | **50.0** | 20.4 | **4.37** | 2.49 | **17.5** | 0.154 | **7.08** |
| **In-Taxonomy (4)** | `H4_sft_v5` | 80 | 21.2 | 11.5 | 31.2 | 20.4 | 5.04 | 4.21 | 20.0 | 0.144 | 7.08 |
| **In-Taxonomy (4)** | `H5_offline_dpo` | 80 | 17.5 | 8.4 | 30.0 | 17.1 | 5.57 | 4.45 | 15.0 | 0.156 | 7.08 |
| **In-Taxonomy (4)** | **`H7_online_dpo_r2`** | 80 | **35.0** | **15.6** | **56.2** | 19.5 | **3.96** | 3.39 | **13.8** | 0.154 | 7.08 |
| **Open-Vocab (2)** | `H4_sft_v5` | 40 | 15.0 | 8.4 | 15.0 | 19.9 | 5.45 | 2.05 | 27.5 | 0.144 | 7.08 |
| **Open-Vocab (2)** | `H5_offline_dpo` | 40 | 15.0 | 8.9 | 15.0 | 21.0 | 5.75 | 0.03 | 30.0 | 0.156 | 7.08 |
| **Open-Vocab (2)** | `H7a_r2_noreplay` | 40 | 7.5 | 3.6 | 12.5 | 15.0 | 6.20 | 0.03 | 85.0 | 0.188 | 7.09 |
| **Open-Vocab (2)** | **`H7_online_dpo_r2`** | 40 | **35.0** | **18.9** | **37.5** | **22.1** | **5.18** | 0.70 | **25.0** | 0.154 | 7.08 |
| **Same-Floor** | **`H7_online_dpo_r2`** | 95 | **36.8** | **17.6** | **52.6** | 21.3 | **3.92** | 2.61 | **17.9** | 0.154 | 7.08 |
| **Cross-Floor** | `H4_sft_v5` / `H5` / **`H7`** | 25 | 8.0 / 4.0 / **28.0** | 4.8 / 2.6 / **13.1** | 20.0 / 12.0 / **40.0** | 14.0 / 16.4 / **16.8** | 7.09 / 7.43 / **6.09** | 5.64 / 0.08 / 2.04 | 24.0 / 20.0 / **16.0** | 0.144–0.156 | 7.08 |

### Per-Category Zero-Shot HM3D-v2 Auto SR (%) (20 Episodes / Class)

| Category | Split | `H0` Geom | `H4` SFT | `H5` Offline DPO | `H7a` R2 No-Replay | **`H7` Online R2+Replay** |
|---|---|---:|---:|---:|---:|---:|
| **Chair** | In-Taxonomy | 15.0 | 35.0 | 40.0 | 25.0 | **60.0** |
| **Couch** | In-Taxonomy | 0.0 | 30.0 | 20.0 | 20.0 | **45.0** |
| **Plant** | In-Taxonomy | 5.0 | 15.0 | 10.0 | **30.0** | 25.0 |
| **TV Monitor** | In-Taxonomy | 5.0 | 5.0 | 0.0 | 5.0 | **10.0** *(50.0% Oracle)* |
| **Bed** | Open-Vocab (Unseen) | 5.0 | 15.0 | 10.0 | 5.0 | **35.0** |
| **Toilet** | Open-Vocab (Unseen) | 5.0 | 15.0 | 20.0 | 10.0 | **35.0** |

> *Full breakdown & standalone latency*: See [results/report_v7_hm3d.md](results/report_v7_hm3d.md) and [results/clean_latency_v7.json](results/clean_latency_v7.json). Standalone zero-concurrency latency on RTX 4090 is `0.1541 s/step` (`6.49 Hz`, `7.08 GB` VRAM) for `H7_online_dpo_r2`, matching `H4_sft_v5` (`0.1440 s/step`, `7.08 GB`).

![HM3D-v2 Zero-Shot Transfer Comparison](assets/figures/hm3d_transfer_comparison_v7.png)
![HM3D-v2 Per-Category Zero-Shot SR](assets/figures/hm3d_category_sr_v7.png)

### Long-Horizon (`max_steps=250`) & Natural `"TV"` Prompt Alignment (`v8`, N=120)

Relaxing the horizon from `80` to `250` steps (uniformly across all groups) and aligning `tv_monitor` from ReplicaCAD's `"TV stand"` to natural `"TV"` widens `H7_online_dpo_r2`'s lead over both SFT and offline DPO from `+15.8 pp` to **`+25.0 pp`** (`48.3%` vs. `23.3%`, **>2×** both baselines):

| Subset | `H4` SFT (`250`) | `H5` Offline DPO (`250`) | **`H7` Online R2+Replay (`250`)** | `H7` Auto SPL / Oracle SR | `H7` vs `H4` / `H5` McNemar `p` |
|---|---:|---:|---:|---:|---:|
| **Overall (`N=120`)** | 23.3% `[15.8, 30.8]` | 23.3% `[15.8, 30.8]` | **48.3%** `[39.2, 57.5]` | **18.8% / 58.3%** | **`3.1e-6` / `3.1e-6`** |
| **In-Taxonomy 4 (`N=80`)** | 23.8% `[15.0, 33.8]` | 22.5% `[13.8, 32.5]` | **48.8%** `[37.5, 60.0]` | **17.8% / 61.2%** | **`0.00018` / `0.000049`** |
| **Open-Vocab 2: `bed`/`toilet` (`N=40`)** | 22.5% `[10.0, 35.0]` | 25.0% `[12.5, 40.0]` | **47.5%** `[32.5, 62.5]` | **20.6% / 52.5%** | **`0.0129` / `0.0352`** |
| **Same-Floor (`N=95`)** | 25.3% | 25.3% | **49.5%** | **19.6% / 59.0%** | — |
| **Cross-Floor (`N=25`)** | 16.0% `[4.0, 32.0]` | 16.0% `[4.0, 32.0]` | **44.0%** `[24.0, 64.0]` | **15.5% / 56.0%** | **`0.0156` / `0.0156`** |

- **Step-Budget Scaling (`80 → 150 → 250`)**: `H7` scales from `35.8% → 45.0% → 48.3%` Auto SR (`48.3% → 55.0% → 58.3%` Oracle SR), while `H4` (`19.2% → 22.5% → 23.3%`) and `H5` (`17.5% → 22.5% → 23.3%`) plateau early.
- **`"TV"` Prompt Alignment**: `H7` jumps **4×** on `tv_monitor` (`10.0% → 40.0%`, `50.0%` Oracle SR) and reaches `65.0%` on `chair`, `60.0%` on unseen `toilet`, `55.0%` on `couch`, `35.0%` on `plant`, and `35.0%` on unseen `bed`.
- **Strict Official Viewpoint Audit** ([results/v8_strict_audit.json](results/v8_strict_audit.json)): **0 fallback-only successes** across all three models (`H4`: `28/28`, `H5`: `28/28`, `H7`: `58/58` strictly within official Habitat viewpoint `DTG ≤ 0.35m`).
- **Paired Statistical Significance** ([results/v8_statistical_tests.csv](results/v8_statistical_tests.csv)): All 12 two-sided exact McNemar comparisons across ReplicaCAD (`O7` vs `O4`: `p=3.4e-5`; vs `O5`: `p=0.0041`; vs `O7a`: `p<1e-8`; vs `A1`: `p=0.0433`) and HM3D-v2 (table above) are significant at `p < 0.05`.

![HM3D-v2 Horizon Scaling and TV Prompt Alignment](assets/figures/v8_hm3d_horizon_and_tv_fix.png)

### External Open-Source Baselines Head-to-Head (`v9`, N=120, `max_steps=250`)

Under the exact same 120 HM3D-v2 episodes, `max_steps=250`, `"TV"` prompt alignment, and strict official Habitat viewpoint criterion (`DTG ≤ 0.35m`), we benchmark two distinct external paradigms alongside our 3B models:
1. **`B1_vlmnav_7b`** (*VLMnav visual-action-marker zero-shot paradigm* on `Qwen2.5-VL-7B-Instruct`, `15.57 GB` VRAM): projects numbered navigable floor waypoints onto RGB and prompts the 7B VLM directly.
2. **`B2_frontier_owlv2`** (*Modular CoW/FBE-Detector paradigm*, `0.92 GB` VRAM): combines the exact same `FrontierMemory` with `google/owlv2-base-patch16-ensemble` (`score ≥ 0.25` fixed threshold, depth-median `≤ 1.2m` stop & bearing-guided approach).

| Group | Paradigm | Overall Auto SR [95% CI] | Auto SPL | Oracle SR | In-Tax (80) | Open-Vocab (40) | Cross-Floor (25) | Clean Lat (s) | FPS | VRAM (GB) | `H7` vs Group `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_vlmnav_7b` | Zero-shot 7B VLMnav | 7.5% `[3.3, 12.5]` | 3.4% | 35.0% | 5.0% | 12.5% | 0.0% | 0.1442 | 6.9 | 15.57 | `< 1e-10` |
| `B2_frontier_owlv2` | Modular Frontier + OWLv2 | 10.8% `[5.8, 16.7]` | 7.1% | 13.3% | 11.2% | 10.0% | 4.0% | **0.0725** | **13.8** | **0.92** | `< 1e-10` |
| `H4_sft_v5_250` | 3B SFT (merged) | 23.3% `[15.8, 30.8]` | 11.2% | 30.0% | 23.8% | 22.5% | 16.0% | 0.1440 | 6.9 | 7.08 | `3.1e-6` |
| `H5_offline_dpo_250` | 3B Offline DPO (merged) | 23.3% `[15.8, 30.8]` | 10.1% | 30.8% | 22.5% | 25.0% | 16.0% | 0.1563 | 6.4 | 7.08 | `3.1e-6` |
| **`H7_online_dpo_r2_250`** | **3B Online Step-DPO R2+Replay** | **48.3%** `[39.2, 57.5]` | **18.8%** | **58.3%** | **48.8%** | **47.5%** | **44.0%** | 0.1541 | 6.5 | 7.08 | — |

> *Why both external paradigms hit opposite bottlenecks*: `B1_vlmnav_7b` reaches `35.0%` Oracle SR (even scoring `25.0%` on unseen `bed`) but suffers severe zero-shot under-stopping (`3.3%` PremStop → `7.5%` Auto SR, `29.7` coll/ep at `15.57 GB`). `B2_frontier_owlv2` is fast and lightweight (`13.8 Hz`, `0.92 GB`) with high stopping conversion (`13/16` reached), but pure geometric frontier lacks semantic room-search priors (`13.3%` Oracle SR, `4.0%` cross-floor). `H7 (3B)` resolves both simultaneously at `7.08 GB` VRAM (`p < 0.002` across all 5 subsets; full details in [results/report_v9.md](results/report_v9.md)).

![v9 External Baselines HM3D-v2 Comparison](assets/figures/v9_external_baselines_hm3d.png)
![v9 On-Device VRAM and Latency Pareto Frontier](assets/figures/v9_pareto_vram_latency.png)

### Direct Mechanism Proof & House-Level Statistical Strengthening (`v10`)

#### Fixed-State Probe of STOP Decision Boundary (`N=720`, 6 Geodesic Bins × 120)

| Model | `P(STOP)` `[0,0.35m]` ↑ | `P(STOP)` `(0.35,1m]` | `P(STOP)` `>2.0m` ↓ | ECE ↓ | Brier ↓ | Probe P / R / F1 (%) | Rollout-60 P / R / F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `O4_sft_v5` | 0.4511 | 0.1902 | 0.0055 | 0.1010 | 0.1105 | 70.4 / 47.5 / 56.7 | 46.3 / 90.5 / 61.3 |
| `O5_offline_dpo` | 0.4468 | 0.1688 | 0.0030 | 0.1137 | 0.1147 | 71.4 / 45.8 / 55.8 | 61.4 / 90.0 / 73.0 |
| `O6_online_dpo_r1` | 0.2650 | 0.1030 | 0.0698 | **0.0605** | 0.1083 | 82.9 / 28.3 / 42.2 | 81.0 / 87.2 / 84.0 |
| **`O7_online_dpo_r2` (Ours)** | **0.2370** | **0.0948** | **0.0735** | **0.0638** | 0.1119 | **82.9** / 28.3 / 42.2 | **85.7 / 89.4 / 87.5** |
| `O7a_r2_noreplay` *(w/o Replay)* | 0.5039 | **0.2904** | **0.1695** | 0.0828 | 0.1039 | **51.8** / 59.2 / 55.2 | **22.4** / 92.9 / **36.1** |
| `A1_no_nll_anchor` *(w/o NLL)* | **0.1411** | 0.0406 | 0.0360 | 0.1135 | **0.1294** | 100.0 / **12.5** / **22.2** | 93.9 / **59.6** / 72.9 |

![STOP Probability vs Geodesic Distance](assets/figures/v10_stop_prob_vs_distance.png)
![STOP Calibration and Precision Recall F1](assets/figures/v10_stop_calibration_prf.png)
![Cross-Round Bidirectional Drift](assets/figures/v10_round_transition.png)

#### House-Level Cluster Bootstrap (35 HM3D Houses), LOHO & Holm-Bonferroni Correction

- **House-Level Cluster 95% CI (10,000 resamples)**: `H7` **`[39.8%, 56.6%]`** vs. `H4` `[16.5%, 30.6%]`, `H5` `[17.0%, 29.6%]`, `B2` `[5.5%, 16.7%]`, `B1` `[2.7%, 12.9%]` (strictly non-overlapping).
- **Per-House Win / Tie / Loss (35 Houses) & LOHO**: `H7` beats `H4` **`18/17/0`** (`Wilcoxon p = 8e-6`), `H5` **`19/15/1`** (`p = 6e-6`), `B1` **`26/9/0`** (`p < 1e-6`), `B2` **`25/9/1`** (`p < 1e-6`). Leave-One-House-Out Auto SR remains tightly within **`[46.09%, 49.57%]`**.
- **Holm-Bonferroni Primary Confirmatory Family (7/7 Significant)**: HM3D `H7` vs. `H4`/`H5` (`p_holm = 0.000012`, `h = 0.529`), `H7` vs. `B1`/`B2` (`p_holm < 1e-6`, `h = 0.983/0.867`), ReplicaCAD `O7` vs. `O4`/`O5`/`O7a` (`p_holm = 0.000068 / 0.004077 / < 1e-6`, `h = 0.512–1.014`). Full 16-row Primary + Secondary table in [results/report_v10_mechanism.md](results/report_v10_mechanism.md).

### Deep Mechanism Ablations & 5-Seed Systemic Stability (`v11`, ReplicaCAD N=60)

- **Online Step-DPO vs. Online SFT (DAgger)**: On identical `R1 ∪ R2` failure states (`270` pairs, `seed=42`), contrastive `O7` (`70.0%` Auto SR, `11.7%` PremStop) beats pure supervised `S1_online_sft_cum` (`61.7%` Auto SR, `21.7%` PremStop) by **`+8.3 pp`** while halving premature stopping; removing replay under Online SFT (`S2_online_sft_r2_noreplay`) likewise triggers over-stopping collapse (`25.0%` Auto SR, `70.0%` PremStop).
- **Replay Strategy Ablation (Fixed `270` Pairs / `68` Steps)**: Cumulative Failure Replay (`O7`: **`70.0%`**) outperforms 1:1:1 class-balanced replay (`R4`: `61.7%`), R1 `FP_STOP`-only replay (`R2`: `53.3%`), random offline experience replay (`R1`: `50.0%`), no replay (`O7a`: `3.3%`), and R1 `FN_STOP`-only replay (`R3`: **`0.0%` Auto SR / `100.0%` PremStop**).
- **Chosen-Action NLL Sweep vs. Reference-KL Regularization**: Sweeping `λ_NLL ∈ {0.0, 0.01, 0.05, 0.10, 0.20, 0.50}` yields `[51.7%, 56.7%, 55.0%, 70.0%, 80.0%, 78.3%]` Auto SR (peaking at **`80.0%` Auto SR / `51.2%` SPL** at `λ_NLL=0.20` and `78.3%` / `53.3%` SPL at `λ_NLL=0.50`), outperforming traditional Reference-KL regularization (`K1`, `λ_KL=0.10`: `63.3%` Auto SR).
- **5-Seed Systemic Stability (`seeds = 42, 123, 2026, 7, 999`)**:

| Arm | Auto SR (`Mean ± Std`) | Auto SPL (`Mean ± Std`) | Oracle SR (`Mean ± Std`) | PremStop (`Mean ± Std`) | Paired `t`-test vs. `O7` |
|---|---:|---:|---:|---:|---:|
| **`O7_Full` (Ours)** | **`73.00 ± 6.71%`** | **`49.04 ± 4.31%`** | `80.00 ± 5.27%` | `10.33 ± 1.83%` | — |
| `A1_NoNLL` *(w/o NLL)* | `59.33 ± 6.41%` | `35.26 ± 5.01%` | **`84.67 ± 2.74%`** | **`2.67 ± 1.90%`** | `t = 7.09, p = 0.0021` |
| `O7a_NoReplay` *(w/o Replay)* | `6.00 ± 2.53%` | `5.34 ± 1.86%` | `7.67 ± 2.53%` | **`93.33 ± 3.54%`** | `t = 27.47, p = 1.0e-5` |

- **100-Pair Counterfactual Label Quality Audit** ([results/v11_label_quality_audit.json](results/v11_label_quality_audit.json)): `100.0%` valid non-conflicting (`0.0%` hard conflicts), `80.0%` strictly clean, and `20.0%` near-boundary (`0.35–0.60m` success edge). Full tables in [results/report_v11_ablations.md](results/report_v11_ablations.md).

![v11 Mechanism Ablations](assets/figures/v11_mechanism_ablations.png)
![v11 5-Seed Systemic Stability](assets/figures/v11_5seed_systemic_collapse.png)

---

## Part 3: PointGoal Navigation & Depth-Noise Robustness (`v4`)

We also benchmark the underlying physical-visual harness and `7B → 3B` LoRA trajectory distillation on **90 fixed PointGoal episodes** (`60` ReplicaCAD Unseen + `30` Cross-Domain across `Skokloster Castle`, `Apartment 1`, and `Van Gogh Room`, `450` rollouts total) without oracle arrival hints.

### Overall 5-Group PointGoal Results (90 Fixed Episodes)

| Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Oracle SPL (%) | Final Dist (m) | Coll/ep | Premature Stop (%) | Latency (s) | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G0_geom_baseline` | **81.1** | **72.2** | 81.1 | 72.2 | 2.01 | 3.89 | 5.6 | 0.001 | 0.00 |
| `G1_3B_free` | 0.0 | 0.0 | 34.4 | 21.1 | 5.69 | 32.23 | 14.4 | 0.118 | 7.07 |
| `G2_3B_harness` | 5.6 | 2.5 | 30.0 | 18.1 | 5.16 | 4.94 | 53.3 | 0.120 | 7.08 |
| `G3_7B_harness` | 0.0 | 0.0 | 77.8 | 52.5 | 4.57 | 9.29 | 0.0 | 0.155 | 15.59 |
| `G4_3B_harness_lora` | **76.7** | **55.8** | 76.7 | 55.8 | 2.41 | 7.61 | 2.2 | 0.157* | 7.27 |

> *Merged Latency*: Table reports dynamic unmerged PEFT (`0.157 s/step`). On a controlled 10-episode benchmark (`rcad_test_000..009`), `merge_and_unload()` reduces latency by **36.4%** to **`0.102 s/step`** (`7.28 GB` VRAM, `98.18%` step-level agreement).

### Depth Sensor Noise Stress Test (`σ = 0.05m` Gaussian + `10%` Dropout, N=60)

| Condition | Group | Auto SR (%) | Auto SPL (%) | Oracle SR (%) | Coll/ep | Premature Stop (%) |
|---|---|---:|---:|---:|---:|---:|
| Clean Depth | `G0_geom_baseline` | 85.0 | 79.2 | 85.0 | 5.80 | 3.3 |
| Noisy Depth | `G0_geom_baseline` | 76.7 | 71.0 | 76.7 | 1.68 | 1.7 |
| Clean Depth | `G3_7B_harness` | 0.0 | 0.0 | 81.7 | 10.28 | 0.0 |
| Noisy Depth | `G3_7B_harness` | 0.0 | 0.0 | 76.7 | 2.13 | 0.0 |
| Clean Depth | `G4_3B_harness_lora` | **78.3** | 58.4 | 78.3 | 10.07 | 0.0 |
| Noisy Depth | `G4_3B_harness_lora` | **78.3** | 52.9 | 78.3 | 1.10 | 0.0 |

> *Why collisions drop under depth noise (`10.07 → 1.10/ep`)*: Both clean and noisy runs execute the same `evaluate_v4.py` collision-counting path. Because `LocalObstacleMemory` queries the *minimum* clearance inside each `0.36m` corridor, zero-mean Gaussian noise induces a one-sided conservative bias (`~0.10–0.15m` clearance margin inflation), raising Harness intervention (`69.8% → 75.9%`) and breaking deterministic greedy corner-rubbing deadlocks (`≥10`-collision episodes in `G4` drop from `13/60` to `1/60`).

![PointGoal Metrics Comparison](assets/figures/metrics_comparison_v4.png)
![Depth Noise Robustness](assets/figures/noise_robustness_v4.png)
![PointGoal Qualitative Trajectories](assets/figures/qualitative_trajectories_v4.png)

---

## Repository Structure

```text
on-device-vlm-nav/
├── assets/figures/                      # 300-DPI figures (v11 ablations/5-seed, v10 probes, v9 baselines, v7/v8 HM3D, v4–v6)
│   ├── v11_mechanism_ablations.png
│   ├── v11_5seed_systemic_collapse.png
│   ├── v10_stop_prob_vs_distance.png
│   ├── v10_stop_calibration_prf.png
│   ├── v10_round_transition.png
│   ├── v9_external_baselines_hm3d.png
│   ├── v9_pareto_vram_latency.png
│   ├── v8_hm3d_horizon_and_tv_fix.png
│   ├── v8_ablation_and_multiseed.png
│   ├── hm3d_transfer_comparison_v7.png
│   ├── hm3d_category_sr_v7.png
│   ├── v6_iterative_progression.png
│   ├── v6_category_gain.png
│   ├── objectnav_metrics_v5.png
│   ├── objectnav_category_sr_v5.png
│   ├── objectnav_qualitative_v5.png
│   ├── metrics_comparison_v4.png
│   ├── efficiency_pareto_v4.png
│   ├── lora_loss_curve.png
│   ├── noise_robustness_v4.png
│   └── qualitative_trajectories_v4.png
├── configs/                             # Experiment config & scene_splits.json (45/15/30)
├── results/                             # CSV/JSON tables, statistical tests, mechanism probes & markdown reports (v4–v11)
├── scripts/                             # End-to-end reproduction scripts (v4 PointGoal, v5/v6 ObjectNav, v7–v11 HM3D, baselines & ablations)
├── src/                                 # Simulator wrapper, physical harness, frontier memory, VLM & metrics
│   ├── env_wrapper.py
│   ├── harness.py
│   ├── frontier_memory.py
│   ├── objectnav_env.py
│   ├── geom_baseline.py
│   ├── vlm_agent.py
│   └── metrics.py
├── tests/                               # Lightweight core invariant unit tests (geometry, parser, DPO boundary, zero-leakage)
│   └── test_core_invariants.py
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Quickstart & Reproduction

**Tested Environment**: Python `3.9`, `torch 2.6.0+cu124`, `transformers 4.57.6`, `peft 0.17.1`, `habitat-sim 0.3.3` (headless CPU rendering `gpu_device_id=-1`). All scripts resolve paths relative to the repository root (overridable via `NAV_PROJECT_ROOT`), expecting datasets under `./data` and pretrained HuggingFace checkpoints (`Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`) under `./models`.

```bash
# 0. Verify core geometric, parser, DPO logprob boundary & zero-leakage invariants
python3 tests/test_core_invariants.py

# 1. Data & zero-leakage scene splits (ReplicaCAD v1.6)
python scripts/download_data.py
python scripts/make_splits.py

# 2. Coordinate-Free Semantic ObjectNav SFT baseline (v5)
python scripts/make_objectnav_splits.py
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 0 --num_shards 2 --gpu 0
python scripts/collect_objectnav_teacher.py --mode collect --split train --shard 1 --num_shards 2 --gpu 1
python scripts/collect_objectnav_teacher.py --mode finalize --num_shards 2
python scripts/train_lora_objectnav.py --epochs 3 --lr 1.5e-4 --oversample_stop 3 --gpu 0
for g in O0_frontier_geom O1_3B_free O2_3B_harness O3_7B_harness O4_3B_harness_lora; do
  python scripts/evaluate_objectnav.py --group $g --gpu 0
done

# 3. Failure-Targeted Iterative Online Step-DPO + Cumulative Failure Replay (v6)
python scripts/export_merged_v5.py
python scripts/mine_online_failures_v6.py --mode mine --round 1 --model_dir ./results/v6_online_dpo/models/sft_v5_merged --split train --shard 0 --num_shards 1 --gpu 0
python scripts/mine_online_failures_v6.py --mode mine --round 1 --model_dir ./results/v6_online_dpo/models/sft_v5_merged --split val --shard 0 --num_shards 1 --gpu 0
python scripts/mine_online_failures_v6.py --mode finalize --round 1 --num_shards 1
python scripts/train_dpo_v6.py \
  --ref_model_dir ./results/v6_online_dpo/models/sft_v5_merged \
  --train_jsonl ./results/v6_online_dpo/r1_train_dpo.jsonl \
  --val_jsonl ./results/v6_online_dpo/r1_val_dpo.jsonl \
  --ckpt_lora_dir ./results/v6_online_dpo/checkpoints/lora_o6_r1 \
  --out_merged_dir ./results/v6_online_dpo/models/o6_online_dpo_r1_merged \
  --log_csv ./results/v6_online_dpo/dpo_log_r1.csv \
  --meta_json ./results/v6_online_dpo/meta_o6_r1.json --epochs 2 --lr 3e-5 --beta 0.1 --nll_coef 0.1
# Repeat mining from o6_online_dpo_r1_merged for Round 2, aggregate R1 U R2 replay buffer, train O7, and evaluate:
for g in O5_offline_dpo O6_online_dpo_r1 O7_online_dpo_r2; do
  python scripts/run_chunked_v6.py scripts/evaluate_v6_dpo.py --group $g --gpu 0 --max_scenes 6
done
python scripts/make_v6_report_and_plots.py

# 4. Zero-Shot Cross-Dataset Transfer on Real 3D Scans (HM3D-v2, v7 & v8)
# Requires official hm3d_val_v0.2 scenes & objectnav_hm3d_v2 validation episodes under ./data
python scripts/make_hm3d_splits_v7.py
for g in H0_frontier_geom H4_sft_v5 H5_offline_dpo H7a_r2_noreplay H7_online_dpo_r2; do
  python scripts/run_chunked_v6.py scripts/evaluate_hm3d_v7.py --group $g --gpu 0 --max_scenes 4
done
python scripts/benchmark_clean_latency_v7.py
python scripts/make_v7_report_and_plots.py

# 5. Reviewer-Grade v8 Extensions (HM3D 250-step + 'TV' alignment, ablations, 3 seeds & statistical tests)
for g in H4_sft_v5_250 H5_offline_dpo_250 H7_online_dpo_r2_250; do
  python scripts/run_chunked_v8.py scripts/evaluate_hm3d_v8.py --group $g --gpu 0 --max_steps 250 --max_scenes 2
done
python scripts/make_v8_report_and_plots.py
python scripts/compute_stats_v8.py

# 6. External Open-Source Baselines Head-to-Head on HM3D-v2 (v9: VLMnav-7B & Frontier+OWLv2)
python scripts/download_owlv2_v9.py
python scripts/run_chunked_v8.py scripts/evaluate_v9_baselines.py --group B1_vlmnav_7b --gpu 0 --max_steps 250 --max_scenes 2
python scripts/run_chunked_v8.py scripts/evaluate_v9_baselines.py --group B2_frontier_owlv2 --gpu 0 --max_steps 250 --max_scenes 4
python scripts/benchmark_clean_latency_v9.py
python scripts/make_v9_report_and_plots.py

# 7. STOP Boundary Mechanism Probe & House-Level Statistical Strengthening (v10)
python scripts/compute_house_stats_v10.py
python scripts/collect_probe_states_v10.py --mode collect --source O7_online_dpo_r2 --chunk_idx 0 --scenes_per_chunk 10 --gpu 0
# (collect remaining shards, then finalize 720 stratified states & extract exact P(STOP|x) for 6 models:)
python scripts/collect_probe_states_v10.py --mode finalize --target_per_bin 120
python scripts/run_probe_inference_v10.py --models O4_sft_v5 O5_offline_dpo O6_online_dpo_r1 O7_online_dpo_r2 O7a_r2_noreplay A1_no_nll_anchor --gpu 0
python scripts/make_v10_report_and_plots.py

# 8. Deep Mechanism Ablations (Online SFT vs DPO, Replay Strategies, NLL vs Ref-KL & 5-Seed Suite, v11)
python scripts/prepare_v11_data_and_audit.py
python scripts/run_v11_queue.py --gpu 0 --exps S1_online_sft_cum S2_online_sft_r2_noreplay R1_random_replay R2_fp_only_replay R3_fn_only_replay R4_balanced_replay N1_nll_001 N2_nll_005 N3_nll_020 N4_nll_050 K1_ref_kl_reg O7_seed7 O7_seed999 O7a_seed123 O7a_seed2026 O7a_seed7 O7a_seed999 A1_seed123 A1_seed2026 A1_seed7 A1_seed999
python scripts/make_v11_report_and_plots.py
```

---

## Limitations & Ongoing Work
- **Multi-Room Horizon & Real-Scan Collision Geometry on HM3D-v2**: In real HM3D houses, `35.0%` (`42/120`) of `H7`'s failures are 80-step exploration timeouts in large multi-room/multi-floor layouts, and irregular doorways/stair railings raise real-scan collisions (`2.49/ep`). Extending the step horizon (`max_steps=150–250`) and adding adaptive doorway-clearance margins should further unlock reachability.
- **Taxonomy Prompt Mismatch (`tv_monitor` → `"TV stand"`) & Small-Object Stopping**: `H7` reaches `50.0%` (`10/20`) of HM3D `tv_monitor` targets (`Oracle SR`) but calls `STOP` on only `2/10`, because ReplicaCAD's `"TV stand"` label does not match wall-mounted flatscreens or desktop monitors without stands; similarly, small/occluded `plant` instances show a `55% → 25%` Oracle-to-Auto stopping gap. Prompting directly with the native category string (`"TV or monitor"`) and adding multi-view close-range verification remain immediate improvements.
- **Privileged Simulator Counterfactuals During Training**: Although deployment and evaluation are strictly coordinate-free and first-person only, training-stage counterfactual preference pairs (`ShortestPathFollower`) rely on simulator navmesh access during offline/online mining rather than unsupervised real-robot self-supervision.
- **Long-Tail Narrow-Corner Deadlocks**: On ReplicaCAD, `10/60` narrow-furniture deadlock episodes account for `87%` of `O7`'s mean collisions (`median = 1`, `mean = 11.28`); lightweight stochastic deadlock escape remains future work.
