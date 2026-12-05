"""v7 Stage 2: Freeze 120 balanced official HM3D-v2 ObjectNav val episodes (80 in-taxonomy + 40 open-vocab)."""
import glob
import gzip
import json
import math
import os
import random
import sys
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim
from src.objectnav_env import multi_goal_geodesic

DATA_DIR = os.path.join(ROOT, "data")
OBJNAV_VAL_DIR = os.path.join(DATA_DIR, "datasets", "objectnav", "hm3d", "v2", "objectnav_hm3d_v2", "val", "content")
OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")

# Official HM3D-v2 category -> (canonical_hm3d_name, prompt_category_key, taxonomy_group)
CAT_MAP = {
    "chair": ("chair", "chair", "in_taxonomy"),
    "couch": ("couch", "sofa", "in_taxonomy"),
    "sofa": ("couch", "sofa", "in_taxonomy"),
    "plant": ("plant", "potted_plant", "in_taxonomy"),
    "tv_monitor": ("tv_monitor", "tv_stand", "in_taxonomy"),
    "bed": ("bed", "bed", "open_vocab"),
    "toilet": ("toilet", "toilet", "open_vocab"),
}
TARGET_CATS = ["chair", "couch", "plant", "tv_monitor", "bed", "toilet"]


def find_hm3d_glb_map():
    glb_map = {}
    for p in glob.glob(os.path.join(DATA_DIR, "**", "*.basis.glb"), recursive=True):
        bn = os.path.basename(p)
        glb_map[bn] = p
    return glb_map


def dedup_viewpoints(vps, grid=0.25):
    out, seen = [], set()
    for v in vps:
        key = (round(v[0] / grid), round(v[1] / 0.5), round(v[2] / grid))
        if key not in seen:
            seen.add(key)
            out.append([round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)])
    return out


def main():
    os.makedirs(OUT_V7, exist_ok=True)
    glb_map = find_hm3d_glb_map()
    print(f"[Stage 2 HM3D] Found {len(glb_map)} .basis.glb files under {DATA_DIR}", flush=True)
    assert len(glb_map) >= 30, f"Expected HM3D val scenes, found only {len(glb_map)}"

    gz_files = sorted(glob.glob(os.path.join(OBJNAV_VAL_DIR, "*.json.gz")))
    print(f"[Stage 2 HM3D] Found {len(gz_files)} official val scene JSONs", flush=True)

    pool_by_cat = {c: [] for c in TARGET_CATS}
    for fp in gz_files:
        d = json.load(gzip.open(fp, "rt"))
        gbc = d.get("goals_by_category", {})
        for ep in d.get("episodes", []):
            raw_cat = ep["object_category"]
            if raw_cat not in CAT_MAP:
                continue
            canon_cat, prompt_cat, tax_grp = CAT_MAP[raw_cat]
            scene_bn = os.path.basename(ep["scene_id"])
            if scene_bn not in glb_map:
                continue
            gkey = f"{scene_bn}_{raw_cat}"
            goals = gbc.get(gkey, [])
            if not goals:
                continue
            vps = []
            centers = []
            for g in goals:
                if "position" in g:
                    centers.append([round(float(x), 4) for x in g["position"]])
                for vp in g.get("view_points", []):
                    vps.append(vp["agent_state"]["position"])
            vps = dedup_viewpoints(vps, grid=0.25)
            if not vps:
                continue
            geo = float(ep.get("info", {}).get("geodesic_distance", 0.0))
            if not (2.0 <= geo <= 25.0):
                continue

            sp = ep["start_position"]
            # Find height difference to closest viewpoint by 3D distance
            nearest_vp = min(vps, key=lambda v: (v[0] - sp[0]) ** 2 + (v[1] - sp[1]) ** 2 + (v[2] - sp[2]) ** 2)
            dy = abs(float(sp[1]) - float(nearest_vp[1]))
            floor_type = "same_floor" if dy < 1.0 else "cross_floor"

            glb_path = glb_map[scene_bn]
            nav_cand = glb_path.replace(".basis.glb", ".basis.navmesh")
            nav_path = nav_cand if os.path.exists(nav_cand) else None

            pool_by_cat[canon_cat].append({
                "orig_episode_id": str(ep["episode_id"]),
                "scene_basename": scene_bn,
                "scene_glb_path": glb_path,
                "navmesh_path": nav_path,
                "hm3d_category": canon_cat,
                "orig_hm3d_category": raw_cat,
                "prompt_category": prompt_cat,
                "taxonomy_group": tax_grp,
                "start_position": [round(float(x), 4) for x in sp],
                "start_rotation": [round(float(x), 5) for x in ep["start_rotation"]],
                "geodesic_dist": round(geo, 4),
                "delta_y_m": round(dy, 3),
                "floor_type": floor_type,
                "max_steps": 80,
                "goal_centers": centers,
                "viewpoints": vps,
            })

    rng = random.Random(42)
    selected = []
    for c in TARGET_CATS:
        cand = pool_by_cat[c]
        print(f"  Category {c:10s}: {len(cand)} valid official episodes available", flush=True)
        # Spread evenly across scenes (round-robin per scene)
        by_sc = {}
        for item in cand:
            by_sc.setdefault(item["scene_basename"], []).append(item)
        sc_keys = sorted(by_sc.keys())
        rng.shuffle(sc_keys)
        for k in sc_keys:
            rng.shuffle(by_sc[k])
        picked = []
        while len(picked) < 20:
            progressed = False
            for k in sc_keys:
                if by_sc[k] and len(picked) < 20:
                    picked.append(by_sc[k].pop())
                    progressed = True
            if not progressed:
                break
        selected.extend(picked)

    # Sort deterministically by scene_basename so chunked eval loads each house once
    selected.sort(key=lambda e: (e["scene_basename"], e["hm3d_category"], e["orig_episode_id"]))
    for i, e in enumerate(selected):
        e["episode_id"] = f"hm3d_test_{i:03d}"

    # Quick sanity load of 1 scene to verify Habitat-Sim loads HM3D .basis.glb + navmesh cleanly
    ep0 = selected[0]
    sim = make_sim(ep0["scene_glb_path"], scene_dataset_cfg=None, navmesh_path=ep0["navmesh_path"], sim_gpu=-1)
    obs = sim.get_sensor_observations()
    dtg0 = multi_goal_geodesic(sim, ep0["start_position"], ep0["viewpoints"])
    sim.close()
    print(f"[Sanity Sim] Loaded {ep0['scene_basename']} OK | rgb={obs['rgb'].shape} | official_geo={ep0['geodesic_dist']:.2f}m vs computed_dtg={dtg0:.2f}m", flush=True)

    counts = {c: sum(1 for e in selected if e["hm3d_category"] == c) for c in TARGET_CATS}
    floors = {fl: sum(1 for e in selected if e["floor_type"] == fl) for fl in ("same_floor", "cross_floor")}
    out = {
        "seed": 42,
        "num_episodes": len(selected),
        "num_unique_scenes": len(set(e["scene_basename"] for e in selected)),
        "category_counts": counts,
        "floor_counts": floors,
        "prompt_mapping": {"chair": "chair", "couch": "sofa", "plant": "potted plant", "tv_monitor": "TV stand", "bed": "bed", "toilet": "toilet"},
        "episodes": selected,
    }
    out_path = os.path.join(OUT_V7, "hm3d_test_120.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Stage 2 HM3D DONE] Saved {len(selected)} episodes across {out['num_unique_scenes']} houses | cats={counts} | floors={floors}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
