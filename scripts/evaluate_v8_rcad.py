"""v8 Parts B & C: Evaluate any merged DPO model on the frozen 60 unseen ReplicaCAD ObjectNav test episodes."""
import argparse
import json
import os
import sys

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim
from src.objectnav_env import aggregate_objectnav_metrics
from src.vlm_agent import VLMAgent
from scripts.evaluate_v6_dpo import run_episode_harness_vlm

OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=80)
    ap.add_argument("--max_scenes", type=int, default=6)
    args = ap.parse_args()

    import torch
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)
    device = f"cuda:{args.gpu}"

    ep_path = os.path.join(OUT_V5, "splits", "test_episodes_objectnav.json")
    eps = json.load(open(ep_path))["episodes"]
    out_dir = args.out_dir or os.path.join(OUT_V8, "rcad_eval", args.group)
    os.makedirs(out_dir, exist_ok=True)
    part_path = os.path.join(out_dir, "partial_results.json")
    summary_path = os.path.join(out_dir, "summary.json")

    if os.path.exists(summary_path):
        print(f"[Eval v8 RCAD] {args.group} already complete! REMAINING_EPS=0", flush=True)
        os._exit(0)

    results = []
    peak_vram_saved = 0.0
    if os.path.exists(part_path):
        pdata = json.load(open(part_path))
        results = pdata.get("results", [])
        peak_vram_saved = float(pdata.get("peak_vram_gb", 0.0))
    done_eids = {r["episode_id"] for r in results}

    todo = [(idx, e) for idx, e in enumerate(eps) if e["episode_id"] not in done_eids]
    if not todo:
        by_cat = {}
        for c in sorted(set(r["target_category"] for r in results)):
            by_cat[c] = aggregate_objectnav_metrics([r for r in results if r["target_category"] == c], peak_vram_saved)
        overall = aggregate_objectnav_metrics(results, peak_vram_saved)
        out = {"group": args.group, "model_dir": args.model_dir, "overall": overall, "by_category": by_cat, "results": results}
        with open(summary_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Eval v8 RCAD DONE] {args.group} -> {overall}", flush=True)
        print(f"[Eval v8 RCAD Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS=0", flush=True)
        os._exit(0)

    by_scene = {}
    for idx, e in todo:
        by_scene.setdefault(e["scene_id"], []).append((idx, e))
    scene_items = list(by_scene.items())[:args.max_scenes]

    print(f"[Eval v8 RCAD] Group={args.group} | GPU={args.gpu} | {len(results)}/{len(eps)} done, running {len(scene_items)} scenes...", flush=True)
    vlm = VLMAgent(args.model_dir, device=device)

    for scene_id, items in scene_items:
        sim = make_sim(
            scene_id,
            scene_dataset_cfg=items[0][1]["scene_dataset_cfg"],
            navmesh_path=items[0][1]["navmesh_path"],
            sim_gpu=-1,
        )
        for idx, ep in items:
            r = run_episode_harness_vlm(sim, args.group, vlm, ep, int(ep.get("max_steps", args.max_steps)), frame_dir=None)
            results.append(r)
            print(
                f"  [{ep['episode_id']} | {ep['target_category']:12s}] AutoSR={r['autonomous_success']} "
                f"OraSR={r['oracle_stop_success']} PremStop={r['premature_stop']} SoftSPL={r['soft_spl']:.2f} "
                f"DTG={r['final_dtg']:.2f}m coll={r['collisions']} steps={r['steps']}",
                flush=True,
            )
        sim.close()
        peak_vram_saved = max(peak_vram_saved, vlm.peak_vram_gb())
        with open(part_path + ".tmp", "w") as f:
            json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
        os.replace(part_path + ".tmp", part_path)

    rem = len(eps) - len(results)
    print(f"[Eval v8 RCAD Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
    if rem == 0:
        order_map = {r["episode_id"]: r for r in results}
        ordered = [order_map[e["episode_id"]] for e in eps]
        by_cat = {}
        for c in sorted(set(r["target_category"] for r in ordered)):
            by_cat[c] = aggregate_objectnav_metrics([r for r in ordered if r["target_category"] == c], peak_vram_saved)
        overall = aggregate_objectnav_metrics(ordered, peak_vram_saved)
        out = {"group": args.group, "model_dir": args.model_dir, "overall": overall, "by_category": by_cat, "results": ordered}
        with open(summary_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Eval v8 RCAD DONE] {args.group} -> {overall}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
