"""v11 Preparation:
  1. Build Part B's 4 fixed-size (270-pair) Replay Strategy Ablation JSONLs (seed=42, zero test leakage)
  2. Run Part E: 100-pair Privileged Counterfactual Label Quality Audit -> v11_label_quality_audit.json
"""
import collections
import json
import os
import random
import re

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V4 = os.path.join(ROOT, "results", "v4_lora")
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V11 = os.path.join(ROOT, "results", "v11_mechanism_ablations")
DATA_DIR = os.path.join(OUT_V11, "replay_splits")
os.makedirs(DATA_DIR, exist_ok=True)


def load_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def save_jsonl(path, items):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def parse_valid_actions_from_prompt(prompt):
    """Extract valid action digits listed under 'Options:' in the ObjectNav prompt."""
    valid = []
    in_opts = False
    for line in prompt.splitlines():
        if line.strip().startswith("Options:"):
            in_opts = True
            continue
        if in_opts:
            m = re.match(r"^(\d)\s*:", line.strip())
            if m:
                valid.append(int(m.group(1)))
    return valid


def main():
    r1 = load_jsonl(os.path.join(OUT_V6, "r1_train_dpo.jsonl"))
    r2 = load_jsonl(os.path.join(OUT_V6, "r2_train_dpo.jsonl"))
    r2_rep = load_jsonl(os.path.join(OUT_V6, "r2_replay_train_dpo.jsonl"))
    offline = load_jsonl(os.path.join(OUT_V6, "offline_train_dpo.jsonl"))
    splits = json.load(open(os.path.join(OUT_V4, "splits", "scene_splits.json")))
    test_scenes = set(splits["unseen_test_scenes"])

    # Verify strict zero-leakage across all source pools
    for name, ds in [("r1", r1), ("r2", r2), ("r2_rep", r2_rep), ("offline", offline)]:
        sc = {d["scene_id"] for d in ds if "scene_id" in d}
        assert len(sc & test_scenes) == 0, f"Leakage detected in {name}: {sc & test_scenes}"

    rng = random.Random(42)
    r2_shuf = list(r2)
    rng.shuffle(r2_shuf)
    off_shuf = list(offline)
    rng.shuffle(off_shuf)

    # 1. R1_random_replay (270): 223 random R2 pairs + 47 random offline pairs
    r1_rand = r2_shuf[:223] + off_shuf[:47]
    save_jsonl(os.path.join(DATA_DIR, "R1_random_replay.jsonl"), r1_rand)

    # 2. R2_fp_only_replay (270): 223 random R2 pairs + all 47 R1 FP_STOP pairs
    r1_fp = [d for d in r1 if d["failure_type"] == "FP_STOP"]
    assert len(r1_fp) == 47
    r2_fp_only = r2_shuf[:223] + r1_fp
    save_jsonl(os.path.join(DATA_DIR, "R2_fp_only_replay.jsonl"), r2_fp_only)

    # 3. R3_fn_only_replay (270): 237 random R2 pairs + all 33 R1 FN_STOP pairs
    r1_fn = [d for d in r1 if d["failure_type"] == "FN_STOP"]
    assert len(r1_fn) == 33
    r3_fn_only = r2_shuf[:237] + r1_fn
    save_jsonl(os.path.join(DATA_DIR, "R3_fn_only_replay.jsonl"), r3_fn_only)

    # 4. R4_balanced_replay (270): 1:1:1 balanced (90 FP_STOP / 90 FN_STOP / 90 COLL_DETOUR) from R1 U R2
    pool_all = r1 + r2
    by_ft = {ft: [d for d in pool_all if d["failure_type"] == ft] for ft in ("FP_STOP", "FN_STOP", "COLL_DETOUR")}
    r4_bal = []
    for ft in ("FP_STOP", "FN_STOP", "COLL_DETOUR"):
        cands = list(by_ft[ft])
        rng.shuffle(cands)
        if len(cands) >= 90:
            r4_bal.extend(cands[:90])
        else:
            # All unique samples + deterministic oversample to reach exact 90
            r4_bal.extend(cands)
            extra = [cands[i % len(cands)] for i in range(90 - len(cands))]
            r4_bal.extend(extra)
    assert len(r4_bal) == 270
    save_jsonl(os.path.join(DATA_DIR, "R4_balanced_replay.jsonl"), r4_bal)

    print("=== PART B REPLAY SPLITS BUILT (ALL 270 PAIRS, ZERO TEST LEAKAGE) ===")
    for nm, ds in [
        ("R1_random_replay", r1_rand),
        ("R2_fp_only_replay", r2_fp_only),
        ("R3_fn_only_replay", r3_fn_only),
        ("R4_balanced_replay", r4_bal),
    ]:
        print(f"  {nm:20s}: N={len(ds)} | {dict(collections.Counter(d['failure_type'] for d in ds))}")

    # =========================================================================
    # PART E: 100-Pair Privileged Counterfactual Label Quality Audit
    # =========================================================================
    rng_e = random.Random(42)
    sample_100 = rng_e.sample(r2_rep, 100)
    by_type = collections.defaultdict(lambda: {"total": 0, "clean_valid": 0, "boundary_ambiguous": 0, "conflict_or_invalid": 0})

    for it in sample_100:
        ft = it["failure_type"]
        yc = int(it["y_chosen"])
        yr = int(it["y_rejected"])
        dtg = float(it.get("dtg", -1.0))
        valid_opts = parse_valid_actions_from_prompt(it["prompt"])

        by_type[ft]["total"] += 1
        # Check hard validity: y_chosen != y_rejected and y_chosen is in valid collision-free prompt options
        if yc == yr or (valid_opts and yc not in valid_opts):
            by_type[ft]["conflict_or_invalid"] += 1
            continue

        if ft == "FP_STOP":
            # Premature stop: y_rejected==0, y_chosen!=0, dtg > 0.35m
            if yr != 0 or yc == 0 or dtg <= 0.35:
                by_type[ft]["conflict_or_invalid"] += 1
            elif dtg <= 0.60:
                # Near-boundary premature stop (0.35m < dtg <= 0.60m): valid label but visually close to goal edge
                by_type[ft]["boundary_ambiguous"] += 1
            else:
                by_type[ft]["clean_valid"] += 1
        elif ft == "FN_STOP":
            # Missed stop: y_chosen==0, y_rejected!=0, dtg <= 0.35m (or inside success region)
            if yc != 0 or yr == 0:
                by_type[ft]["conflict_or_invalid"] += 1
            elif dtg > 0.35:
                # Inside 1.0m AABB exterior region but dtg to viewpoint > 0.35m
                by_type[ft]["boundary_ambiguous"] += 1
            else:
                by_type[ft]["clean_valid"] += 1
        else:  # COLL_DETOUR
            # Safe open-slot detour: y_chosen != 0, collision-free slot in valid_opts
            if yc == 0:
                by_type[ft]["conflict_or_invalid"] += 1
            elif dtg <= 0.35:
                # Already inside success region while labeled as detour
                by_type[ft]["boundary_ambiguous"] += 1
            else:
                by_type[ft]["clean_valid"] += 1

    tot = sum(v["total"] for v in by_type.values())
    tot_clean = sum(v["clean_valid"] for v in by_type.values())
    tot_amb = sum(v["boundary_ambiguous"] for v in by_type.values())
    tot_inv = sum(v["conflict_or_invalid"] for v in by_type.values())

    audit_out = {
        "sample_size": tot,
        "seed": 42,
        "source_file": "results/v6_online_dpo/r2_replay_train_dpo.jsonl",
        "overall": {
            "strictly_clean_pct": round(100.0 * tot_clean / tot, 2),
            "boundary_ambiguous_pct": round(100.0 * tot_amb / tot, 2),
            "conflict_or_invalid_pct": round(100.0 * tot_inv / tot, 2),
            "valid_non_conflicting_pct": round(100.0 * (tot_clean + tot_amb) / tot, 2),
        },
        "by_failure_type": dict(by_type),
    }
    audit_path = os.path.join(OUT_V11, "v11_label_quality_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit_out, f, indent=2)
    print("\n=== PART E: 100-PAIR LABEL QUALITY AUDIT ===")
    print(json.dumps(audit_out, indent=2))


if __name__ == "__main__":
    main()
