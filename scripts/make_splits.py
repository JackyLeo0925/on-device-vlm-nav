"""Stage 1: Zero-leakage 60/15/30 ReplicaCAD scene split + 60 unseen & 30 cross-domain fixed episodes."""
import glob, json, math, os, random, sys
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, geodesic_dist, yaw_to_quat

RCAD_DIR = os.path.join(ROOT, "data", "replica_cad")
DS_CFG = os.path.join(RCAD_DIR, "replicaCAD.scene_dataset_config.json")
SPLIT_DIR = os.path.join(ROOT, "results", "v4_lora", "splits")
V3_EPS = os.path.join(ROOT, "data", "episodes_30.json")


def find_navmesh(scene_stem):
    cand = os.path.join(RCAD_DIR, "navmeshes", f"{scene_stem}.navmesh")
    return cand if os.path.exists(cand) else None


def sample_scene_episodes(scene_stem, n_eps, seed, split_name, ep_prefix, start_idx, lo=3.0, hi=9.0):
    nav_path = find_navmesh(scene_stem)
    sim = make_sim(scene_stem, scene_dataset_cfg=DS_CFG, navmesh_path=nav_path, sim_gpu=-1)
    pf = sim.pathfinder
    pf.seed(seed)
    rng = np.random.RandomState(seed)

    eps = []
    # Relax upper/lower slightly only if a small apartment layout has max geodesic < 3.2m
    for pass_id, (cur_lo, cur_hi, obs_min) in enumerate([(lo, hi, 0.22), (2.5, 9.5, 0.16)]):
        tries = 0
        while len(eps) < n_eps and tries < 8000:
            tries += 1
            s = np.array(pf.get_random_navigable_point(), dtype=np.float64)
            g = np.array(pf.get_random_navigable_point(), dtype=np.float64)
            if not ( pf.is_navigable(s) and pf.is_navigable(g) ):
                continue
            if abs(s[1] - g[1]) > 0.35:
                continue
            if pf.distance_to_closest_obstacle(s) < obs_min or pf.distance_to_closest_obstacle(g) < 0.18:
                continue
            if any(np.linalg.norm(s - np.array(e["start_pos"])) < 0.5 for e in eps):
                continue
            d = geodesic_dist(sim, s, g)
            if cur_lo <= d <= cur_hi and math.isfinite(d):
                yaw_deg = float(rng.uniform(-180.0, 180.0))
                q = yaw_to_quat(math.radians(yaw_deg))
                idx = start_idx + len(eps)
                eps.append({
                    "episode_id": f"{ep_prefix}_{idx:03d}",
                    "domain": "replicacad",
                    "split": split_name,
                    "scene_id": scene_stem,
                    "scene_dataset_cfg": DS_CFG,
                    "navmesh_path": nav_path,
                    "start_pos": [round(float(x), 4) for x in s],
                    "start_rot": [round(float(q.w), 6), round(float(q.x), 6), round(float(q.y), 6), round(float(q.z), 6)],
                    "start_yaw_deg": round(yaw_deg, 2),
                    "goal_pos": [round(float(x), 4) for x in g],
                    "geodesic_dist": round(d, 4),
                })
        if len(eps) == n_eps:
            break
    sim.close()
    assert len(eps) == n_eps, f"Could only sample {len(eps)}/{n_eps} for {scene_stem}"
    return eps


def convert_crossdomain_v3():
    raw = json.load(open(V3_EPS))["episodes"]
    out = []
    for i, e in enumerate(raw):
        q = yaw_to_quat(math.radians(e["start_yaw_deg"]))
        out.append({
            "episode_id": f"cd_{i:03d}",
            "orig_v3_id": e["episode_id"],
            "domain": "cross_domain",
            "split": "cross_domain_test",
            "scene_id": e["scene_path"],
            "scene_name": e["scene_name"],
            "scene_dataset_cfg": None,
            "navmesh_path": None,
            "start_pos": e["start_position"],
            "start_rot": [round(float(q.w), 6), round(float(q.x), 6), round(float(q.y), 6), round(float(q.z), 6)],
            "start_yaw_deg": e["start_yaw_deg"],
            "goal_pos": e["goal_position"],
            "geodesic_dist": e["geodesic_distance"],
        })
    return out


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    all_files = sorted(glob.glob(os.path.join(RCAD_DIR, "configs", "scenes", "*.scene_instance.json")))
    # Exclude empty_stage; Meta's public ReplicaCAD v1.6 ships 90 furnished apartments (apt_0..5 + v3_sc0..3_staging_00..20)
    stems = sorted([
        os.path.basename(f).replace(".scene_instance.json", "")
        for f in all_files if "empty_stage" not in os.path.basename(f)
    ])
    print(f"Discovered {len(stems)} valid furnished apartment scenes in public ReplicaCAD v1.6.")
    assert len(stems) == 90, f"Expected 90 public furnished ReplicaCAD scenes, got {len(stems)}"

    rng = random.Random(42)
    shuffled = list(stems)
    rng.shuffle(shuffled)
    train_scenes = sorted(shuffled[:45])
    val_scenes = sorted(shuffled[45:60])
    test_scenes = sorted(shuffled[60:90])

    assert len(train_scenes) == 45 and len(val_scenes) == 15 and len(test_scenes) == 30
    assert (set(train_scenes) & set(val_scenes)) == set()
    assert (set(train_scenes) & set(test_scenes)) == set()
    assert (set(val_scenes) & set(test_scenes)) == set()
    assert len(set(train_scenes) | set(val_scenes) | set(test_scenes)) == 90
    print("ZERO-LEAKAGE SCENE SPLIT ASSERTIONS PASSED: 45 Train / 15 Val / 30 Unseen Test (disjoint = True)")

    split_obj = {
        "seed": 42,
        "dataset": "ai-habitat/ReplicaCAD_dataset (v1.6 public release; v3_sc4 held out privately by Meta)",
        "total_furnished_scenes": 90,
        "counts": {"train": 45, "val": 15, "unseen_test": 30},
        "train_scenes": train_scenes, "val_scenes": val_scenes, "unseen_test_scenes": test_scenes,
    }
    json.dump(split_obj, open(os.path.join(SPLIT_DIR, "scene_splits.json"), "w"), indent=2)

    # Sample fixed episodes: 60 Unseen Test (30x2), 180 Train (45x4), 30 Val (15x2)
    for name, s_list, per_sc, pref, fn in [
        ("unseen_test", test_scenes, 2, "rcad_test", "test_episodes_replicacad.json"),
        ("train", train_scenes, 4, "rcad_train", "train_episodes_replicacad.json"),
        ("val", val_scenes, 2, "rcad_val", "val_episodes_replicacad.json"),
    ]:
        bag = []
        for idx_s, sc in enumerate(s_list):
            eps = sample_scene_episodes(sc, per_sc, seed=4200 + idx_s * 17, split_name=name,
                                        ep_prefix=pref, start_idx=len(bag), lo=3.0, hi=9.0)
            bag.extend(eps)
        # Strict check for unseen_test [3.0, 9.0]
        if name == "unseen_test":
            assert all(3.0 <= e["geodesic_dist"] <= 9.0 for e in bag), "Unseen test dist out of [3.0, 9.0]!"
        json.dump({"num_episodes": len(bag), "max_steps": 60, "episodes": bag},
                  open(os.path.join(SPLIT_DIR, fn), "w"), indent=2)
        print(f"Saved {fn}: {len(bag)} episodes (min_geo={min(e['geodesic_dist'] for e in bag):.2f}m, max_geo={max(e['geodesic_dist'] for e in bag):.2f}m)")

    cd_eps = convert_crossdomain_v3()
    assert len(cd_eps) == 30
    json.dump({"num_episodes": 30, "max_steps": 60, "episodes": cd_eps},
              open(os.path.join(SPLIT_DIR, "test_episodes_crossdomain.json"), "w"), indent=2)
    print("Saved test_episodes_crossdomain.json: 30 episodes (reused from v3 fixed manifest)")


if __name__ == "__main__":
    main()
