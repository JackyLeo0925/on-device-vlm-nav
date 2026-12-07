"""v11 Dual-GPU Queue Runner: trains, merges, evaluates on 60 unseen ReplicaCAD episodes, then cleans 7GB merged dir (keeping LoRA ckpt & summary.json)."""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
PY = sys.executable
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V11 = os.path.join(ROOT, "results", "v11_mechanism_ablations")
REF_R1 = os.path.join(OUT_V6, "models", "o6_online_dpo_r1_merged")
TR_REP = os.path.join(OUT_V6, "r2_replay_train_dpo.jsonl")
VA_REP = os.path.join(OUT_V6, "r2_replay_val_dpo.jsonl")
TR_R2 = os.path.join(OUT_V6, "r2_train_dpo.jsonl")
VA_R2 = os.path.join(OUT_V6, "r2_val_dpo.jsonl")
SPLIT_DIR = os.path.join(OUT_V11, "replay_splits")

# Complete 21-experiment manifest: (name, mode, train_jsonl, val_jsonl, nll_coef, kl_coef, seed)
ALL_EXPS = {
    # Part A: Online SFT (DAgger) vs Online DPO
    "S1_online_sft_cum": ("online_sft", TR_REP, VA_REP, 0.0, 0.0, 42),
    "S2_online_sft_r2_noreplay": ("online_sft", TR_R2, VA_R2, 0.0, 0.0, 42),
    # Part B: Replay Strategy Ablation (all 270 pairs, 68 steps)
    "R1_random_replay": ("dpo", os.path.join(SPLIT_DIR, "R1_random_replay.jsonl"), VA_REP, 0.1, 0.0, 42),
    "R2_fp_only_replay": ("dpo", os.path.join(SPLIT_DIR, "R2_fp_only_replay.jsonl"), VA_REP, 0.1, 0.0, 42),
    "R3_fn_only_replay": ("dpo", os.path.join(SPLIT_DIR, "R3_fn_only_replay.jsonl"), VA_REP, 0.1, 0.0, 42),
    "R4_balanced_replay": ("dpo", os.path.join(SPLIT_DIR, "R4_balanced_replay.jsonl"), VA_REP, 0.1, 0.0, 42),
    # Part C: Chosen-Action NLL Sweep + Reference-KL Control
    "N1_nll_001": ("dpo", TR_REP, VA_REP, 0.01, 0.0, 42),
    "N2_nll_005": ("dpo", TR_REP, VA_REP, 0.05, 0.0, 42),
    "N3_nll_020": ("dpo", TR_REP, VA_REP, 0.20, 0.0, 42),
    "N4_nll_050": ("dpo", TR_REP, VA_REP, 0.50, 0.0, 42),
    "K1_ref_kl_reg": ("dpo_kl", TR_REP, VA_REP, 0.0, 0.1, 42),
    # Part D: 5-Seed Systemic Stability (10 new runs: O7 x2, O7a x4, A1 x4)
    "O7_seed7": ("dpo", TR_REP, VA_REP, 0.1, 0.0, 7),
    "O7_seed999": ("dpo", TR_REP, VA_REP, 0.1, 0.0, 999),
    "O7a_seed123": ("dpo", TR_R2, VA_R2, 0.1, 0.0, 123),
    "O7a_seed2026": ("dpo", TR_R2, VA_R2, 0.1, 0.0, 2026),
    "O7a_seed7": ("dpo", TR_R2, VA_R2, 0.1, 0.0, 7),
    "O7a_seed999": ("dpo", TR_R2, VA_R2, 0.1, 0.0, 999),
    "A1_seed123": ("dpo", TR_REP, VA_REP, 0.0, 0.0, 123),
    "A1_seed2026": ("dpo", TR_REP, VA_REP, 0.0, 0.0, 2026),
    "A1_seed7": ("dpo", TR_REP, VA_REP, 0.0, 0.0, 7),
    "A1_seed999": ("dpo", TR_REP, VA_REP, 0.0, 0.0, 999),
}


def run_one(name, gpu):
    mode, tr, va, nll_c, kl_c, seed = ALL_EXPS[name]
    eval_dir = os.path.join(OUT_V11, "eval", name)
    sum_path = os.path.join(eval_dir, "summary.json")
    if os.path.exists(sum_path):
        print(f"[v11 Queue] {name} already evaluated ({sum_path}), skipping.", flush=True)
        return

    ckpt_dir = os.path.join(OUT_V11, "checkpoints", f"lora_{name}")
    merged_dir = os.path.join(OUT_V11, "models", f"{name}_merged")
    log_csv = os.path.join(OUT_V11, "logs", f"log_{name}.csv")
    meta_json = os.path.join(OUT_V11, "logs", f"meta_{name}.json")
    os.makedirs(os.path.dirname(log_csv), exist_ok=True)

    print(f"\n================ [v11 START] {name} (mode={mode}, nll={nll_c}, kl={kl_c}, seed={seed}, GPU={gpu}) ================", flush=True)
    train_cmd = [
        PY, os.path.join(ROOT, "scripts", "train_v11.py"),
        "--mode", mode,
        "--ref_model_dir", REF_R1,
        "--train_jsonl", tr,
        "--val_jsonl", va,
        "--ckpt_lora_dir", ckpt_dir,
        "--out_merged_dir", merged_dir,
        "--log_csv", log_csv,
        "--meta_json", meta_json,
        "--epochs", "2", "--lr", "1.5e-5", "--beta", "0.1",
        "--nll_coef", str(nll_c), "--kl_coef", str(kl_c),
        "--grad_accum", "8", "--eval_every", "8",
        "--seed", str(seed), "--gpu", str(gpu),
    ]
    subprocess.run(train_cmd, check=True)

    eval_cmd = [
        PY, os.path.join(ROOT, "scripts", "run_chunked_v8.py"),
        os.path.join(ROOT, "scripts", "evaluate_v8_rcad.py"),
        "--group", name,
        "--model_dir", merged_dir,
        "--out_dir", eval_dir,
        "--gpu", str(gpu),
        "--max_scenes", "6",
    ]
    subprocess.run(eval_cmd, check=True)

    assert os.path.exists(sum_path), f"Expected {sum_path} after eval!"
    # Free 7GB merged weights after eval finishes (LoRA checkpoint is preserved for 100% reproducibility)
    if os.path.exists(merged_dir):
        shutil.rmtree(merged_dir, ignore_errors=True)
        print(f"[v11 Cleanup] Removed temporary merged weights {merged_dir} (LoRA ckpt kept).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--exps", nargs="+", required=True)
    args = ap.parse_args()
    for name in args.exps:
        run_one(name, args.gpu)
    print(f"\n[v11 Queue DONE on GPU {args.gpu}] Completed: {args.exps}", flush=True)


if __name__ == "__main__":
    main()
