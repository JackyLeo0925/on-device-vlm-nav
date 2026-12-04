"""Stage 1 (v5 ObjectNav): Scan 90 ReplicaCAD scenes for furniture categories & freeze zero-leakage splits."""
import json
import math
import os
import random
import sys
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim
from src.objectnav_env import (
    CATEGORY_PATTERNS,
    extract_scene_objects,
    sample_instance_viewpoints,
    multi_goal_geodesic,
    is_facing_target_close,
)

RCAD_DIR = os.path.join(ROOT, "data", "replica_cad")
DS_CFG = os.path.join(RCAD_DIR, "replicaCAD.scene_dataset_config.json")
V4_SPLITS = os.path.join(ROOT, "results", "v4_lora", "splits", "scene_splits.json")
OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
SPLIT_DIR = os.path.join(OUT_V5, "splits")


def find_navmesh(scene_stem):
    cand = os.path.join(RCAD_DIR, "navmeshes", f"{scene_stem}.navmesh")
    return cand if os.path.exists(cand) else None


def sample_start_for_category(sim, instances, viewpoints, rng, lo=3.5, hi=12.0):
    """Sample a navigable start pose with geodesic DTG in [lo, hi] and NOT closely facing the target."""
    pf = sim.pathfinder
    # First pass strict [3.5, 12.0], second pass relaxed only if a small studio apartment has shorter max distance
    for cur_lo, cur_hi, obs_min in [(lo, hi, 0.22), (3.5, 12.0, 0.14), (3.0, 12.0, 0.14)]:
        for _ in range(4000):
            s = pf.get_random_navigable_point()
            if np.any(np.isnan(s)):
                continue
            if pf.distance_to_closest_obstacle(s) < obs_min:
                continue
            dtg = multi_goal_geodesic(sim, s, viewpoints)
            if not (cur_lo <= dtg <= cur_hi):
                continue
            # Sample heading not closely facing any target instance
            for _ in range(12):
                yaw_deg = float(rng.uniform(-180.0, 180.0))
                if not is_facing_target_close(s, math.radians(yaw_deg), instances, max_dist=4.5, half_fov_deg=45.0):
                    return s, yaw_deg, dtg
    return None


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    v4 = json.load(open(V4_SPLITS))
    train_scenes = list(v4["train_scenes"])
    val_scenes = list(v4["val_scenes"])
    test_scenes = list(v4["unseen_test_scenes"])

    # Strict zero-leakage assertions
    assert len(set(train_scenes) & set(val_scenes)) == 0, "Train/Val overlap!"
    assert len(set(train_scenes) & set(test_scenes)) == 0, "Train/Test overlap!"
    assert len(set(val_scenes) & set(test_scenes)) == 0, "Val/Test overlap!"
    assert len(train_scenes) == 45 and len(val_scenes) == 15 and len(test_scenes) == 30
    print(f"[Stage 1] Verified zero-leakage splits: {len(train_scenes)} Train / {len(val_scenes)} Val / {len(test_scenes)} Unseen Test", flush=True)

    all_cats = list(CATEGORY_PATTERNS.keys())
    stats = {
        split_name: {c: {"scenes_present": 0, "scenes_with_viewpoints": 0, "total_instances": 0} for c in all_cats}
        for split_name in ("train", "val", "unseen_test")
    }

    scene_cache = {}
    split_lists = [("train", train_scenes), ("val", val_scenes), ("unseen_test", test_scenes)]

    print("[Stage 1] Scanning all 90 ReplicaCAD scenes for rigid & articulated furniture...", flush=True)
    for split_name, sc_list in split_lists:
        for sid in sc_list:
            sim = make_sim(sid, scene_dataset_cfg=DS_CFG, navmesh_path=find_navmesh(sid), sim_gpu=-1)
            by_cat = extract_scene_objects(sim, all_cats)
            # Determine floor height from a random navigable point
            p0 = sim.pathfinder.get_random_navigable_point()
            floor_y = float(p0[1]) if not np.any(np.isnan(p0)) else 0.0

            cat_data = {}
            for c in all_cats:
                insts = by_cat[c]
                if insts:
                    stats[split_name][c]["scenes_present"] += 1
                    stats[split_name][c]["total_instances"] += len(insts)
                vps = []
                for inst in insts:
                    vps.extend(sample_instance_viewpoints(sim, inst, margin=1.0, step=0.25, floor_y=floor_y))
                if vps:
                    stats[split_name][c]["scenes_with_viewpoints"] += 1
                    cat_data[c] = {"instances": insts, "viewpoints": vps}
            scene_cache[sid] = cat_data
            sim.close()
        print(f"  Scanned {split_name} ({len(sc_list)} scenes)", flush=True)

    # Select categories present with valid viewpoints in >= 70% of every split
    split_sizes = {"train": len(train_scenes), "val": len(val_scenes), "unseen_test": len(test_scenes)}
    selected_cats = []
    for c in all_cats:
        ok = all(
            stats[sp][c]["scenes_with_viewpoints"] >= int(0.70 * split_sizes[sp])
            for sp in ("train", "val", "unseen_test")
        )
        if ok:
            selected_cats.append(c)

    cat_summary = {
        "seed": 42,
        "total_scenes_scanned": 90,
        "split_counts": split_sizes,
        "candidate_categories": all_cats,
        "selected_categories": selected_cats,
        "per_split_stats": stats,
    }
    with open(os.path.join(OUT_V5, "category_stats.json"), "w") as f:
        json.dump(cat_summary, f, indent=2)
    print(f"[Stage 1] Selected {len(selected_cats)} categories: {selected_cats}", flush=True)
    for c in all_cats:
        tr = stats["train"][c]["scenes_with_viewpoints"]
        va = stats["val"][c]["scenes_with_viewpoints"]
        te = stats["unseen_test"][c]["scenes_with_viewpoints"]
        print(f"  {c:14s}: Train {tr}/45 | Val {va}/15 | Test {te}/30", flush=True)

    # Helper to generate balanced episodes for a split
    def build_split_episodes(split_name, sc_list, eps_per_scene, seed_base, prefix):
        rng = np.random.RandomState(seed_base)
        py_rng = random.Random(seed_base)
        cat_counts = {c: 0 for c in selected_cats}
        episodes = []
        ep_idx = 0

        for s_i, sid in enumerate(sc_list):
            sim = make_sim(sid, scene_dataset_cfg=DS_CFG, navmesh_path=find_navmesh(sid), sim_gpu=-1)
            sim.pathfinder.seed(seed_base + s_i * 17)
            avail_cats = [c for c in selected_cats if c in scene_cache[sid]]
            # Sort available categories by least used globally (with deterministic random tie-break)
            py_rng.shuffle(avail_cats)
            avail_cats.sort(key=lambda c: cat_counts[c])

            chosen_here = 0
            for c in avail_cats:
                if chosen_here >= eps_per_scene:
                    break
                cdata = scene_cache[sid][c]
                res = sample_start_for_category(sim, cdata["instances"], cdata["viewpoints"], rng, lo=3.5, hi=12.0)
                if res is None:
                    continue
                s_pos, yaw_deg, dtg = res
                episodes.append({
                    "episode_id": f"{prefix}_{ep_idx:03d}",
                    "split": split_name,
                    "scene_id": sid,
                    "scene_dataset_cfg": DS_CFG,
                    "navmesh_path": find_navmesh(sid),
                    "target_category": c,
                    "start_pos": [round(float(x), 4) for x in s_pos],
                    "start_yaw_deg": round(float(yaw_deg), 2),
                    "geodesic_dist": round(float(dtg), 4),
                    "max_steps": 80,
                    "instances": cdata["instances"],
                    "viewpoints": cdata["viewpoints"],
                })
                cat_counts[c] += 1
                ep_idx += 1
                chosen_here += 1
            sim.close()

        print(f"[Stage 1] Built {split_name}: {len(episodes)} episodes | per-cat: {cat_counts}", flush=True)
        return episodes, cat_counts

    test_eps, test_cc = build_split_episodes("unseen_test", test_scenes, eps_per_scene=2, seed_base=42, prefix="objnav_test")
    val_eps, val_cc = build_split_episodes("val", val_scenes, eps_per_scene=2, seed_base=1042, prefix="objnav_val")
    train_eps, train_cc = build_split_episodes("train", train_scenes, eps_per_scene=4, seed_base=2042, prefix="objnav_train")

    for name, eps, cc in [
        ("test_episodes_objectnav.json", test_eps, test_cc),
        ("val_episodes_objectnav.json", val_eps, val_cc),
        ("train_episodes_objectnav.json", train_eps, train_cc),
    ]:
        with open(os.path.join(SPLIT_DIR, name), "w") as f:
            json.dump({
                "seed": 42,
                "max_steps": 80,
                "selected_categories": selected_cats,
                "category_counts": cc,
                "num_episodes": len(eps),
                "episodes": eps,
            }, f, indent=2)

    print("[Stage 1] DONE! Saved splits to", SPLIT_DIR, flush=True)


if __name__ == "__main__":
    main()
