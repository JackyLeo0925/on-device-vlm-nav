"""v12 Part A1: Freeze 500 stratified official HM3D-v2 ObjectNav val episodes covering all 36 real houses & 6 categories (seed=42)."""
import glob
import gzip
import json
import os
import random
import sys

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from scripts.make_hm3d_splits_v7 import find_hm3d_glb_map, dedup_viewpoints, OBJNAV_VAL_DIR, TARGET_CATS

OUT_V12 = os.path.join(ROOT, "results", "v12_hm3d500_vlfm")

CAT_MAP_V12 = {
    "chair": ("chair", "chair", "in_taxonomy"),
    "couch": ("couch", "sofa", "in_taxonomy"),
    "sofa": ("couch", "sofa", "in_taxonomy"),
    "plant": ("plant", "potted_plant", "in_taxonomy"),
    "tv_monitor": ("tv_monitor", "TV", "in_taxonomy"),
    "bed": ("bed", "bed", "open_vocab"),
    "toilet": ("toilet", "toilet", "open_vocab"),
}


def main():
    os.makedirs(OUT_V12, exist_ok=True)
    glb_map = find_hm3d_glb_map()
    gz_files = sorted(glob.glob(os.path.join(OBJNAV_VAL_DIR, "*.json.gz")))
    print(f"[v12 HM3D-500] Found {len(glb_map)} GLBs and {len(gz_files)} official val scene JSONs", flush=True)

    pool_by_cat = {c: [] for c in TARGET_CATS}
    for fp in gz_files:
        d = json.load(gzip.open(fp, "rt"))
        gbc = d.get("goals_by_category", {})
        for ep in d.get("episodes", []):
            raw_cat = ep["object_category"]
            if raw_cat not in CAT_MAP_V12:
                continue
            canon_cat, prompt_cat, tax_grp = CAT_MAP_V12[raw_cat]
            scene_bn = os.path.basename(ep["scene_id"])
            if scene_bn not in glb_map:
                continue
            goals = gbc.get(f"{scene_bn}_{raw_cat}", [])
            if not goals:
                continue
            vps = []
            for g in goals:
                for vp in g.get("view_points", []):
                    vps.append(vp["agent_state"]["position"])
            vps = dedup_viewpoints(vps, grid=0.25)
            if not vps:
                continue
            geo = float(ep.get("info", {}).get("geodesic_distance", 0.0))
            if not (2.0 <= geo <= 25.0):
                continue

            sp = ep["start_position"]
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
                "max_steps": 250,
                "viewpoints": vps,
            })

    total_avail = sum(len(v) for v in pool_by_cat.values())
    all_scenes = sorted({e["scene_basename"] for v in pool_by_cat.values() for e in v})
    print(f"[v12 HM3D-500] Total valid official episodes: {total_avail} across {len(all_scenes)} houses", flush=True)
    for c in TARGET_CATS:
        print(f"  {c:12s}: {len(pool_by_cat[c])} available", flush=True)

    # Stratified proportional-balanced allocation totaling exact 500 episodes across all 6 categories & all 36 houses
    # Target ~83-84 per class where available, redistributing any shortfall proportionally
    rng = random.Random(42)
    quotas = {c: min(len(pool_by_cat[c]), 84 if c in ("chair", "couch") else 83) for c in TARGET_CATS}
    rem_needed = 500 - sum(quotas.values())
    if rem_needed > 0:
        for c in sorted(TARGET_CATS, key=lambda k: len(pool_by_cat[k]) - quotas[k], reverse=True):
            spare = len(pool_by_cat[c]) - quotas[c]
            add = min(spare, rem_needed)
            quotas[c] += add
            rem_needed -= add
    assert sum(quotas.values()) == 500, f"Quota sum={sum(quotas.values())}"

    selected = []
    for c in TARGET_CATS:
        q = quotas[c]
        by_sc = {}
        for item in pool_by_cat[c]:
            by_sc.setdefault(item["scene_basename"], []).append(item)
        sc_keys = sorted(by_sc.keys())
        rng.shuffle(sc_keys)
        for k in sc_keys:
            rng.shuffle(by_sc[k])
        picked = []
        while len(picked) < q:
            progressed = False
            for k in sc_keys:
                if by_sc[k] and len(picked) < q:
                    picked.append(by_sc[k].pop())
                    progressed = True
            if not progressed:
                break
        selected.extend(picked)

    selected.sort(key=lambda e: (e["scene_basename"], e["hm3d_category"], e["orig_episode_id"]))
    for i, e in enumerate(selected):
        e["episode_id"] = f"hm3d500_{i:03d}"

    counts = {c: sum(1 for e in selected if e["hm3d_category"] == c) for c in TARGET_CATS}
    floors = {fl: sum(1 for e in selected if e["floor_type"] == fl) for fl in ("same_floor", "cross_floor")}
    n_houses = len(set(e["scene_basename"] for e in selected))
    out = {
        "seed": 42,
        "num_episodes": len(selected),
        "num_unique_scenes": n_houses,
        "category_counts": counts,
        "floor_counts": floors,
        "prompt_mapping": {"chair": "chair", "couch": "sofa", "plant": "potted plant", "tv_monitor": "TV", "bed": "bed", "toilet": "toilet"},
        "episodes": selected,
    }
    out_path = os.path.join(OUT_V12, "hm3d_test_500.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[v12 HM3D-500 DONE] Saved {len(selected)} episodes across {n_houses} houses | cats={counts} | floors={floors}", flush=True)


if __name__ == "__main__":
    main()
