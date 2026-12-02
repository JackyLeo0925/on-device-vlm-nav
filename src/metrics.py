"""Standard navigation metrics (Anderson et al. SPL, Autonomous & Oracle-Stop SR/SPL)."""
import numpy as np


def compute_episode_metrics(
    geo_start,
    final_geo,
    min_geo,
    stopped,
    path_length,
    path_at_first_reach,
    collisions,
    steps,
    vlm_calls,
    skipped_steps,
    intervened_steps,
    step_latencies,
):
    auto_succ = bool(stopped and final_geo < 1.0)
    oracle_succ = bool(min_geo < 1.0)
    # Premature Stop: outputting STOP when true geodesic distance >= 1.0 m
    premature_stop = bool(stopped and final_geo >= 1.0)

    auto_spl = float(geo_start / max(path_length, geo_start, 1e-6)) if auto_succ else 0.0
    if oracle_succ and path_at_first_reach is not None:
        oracle_spl = float(geo_start / max(path_at_first_reach, geo_start, 1e-6))
    else:
        oracle_spl = 0.0

    return {
        "autonomous_success": int(auto_succ),
        "autonomous_spl": round(auto_spl, 6),
        "oracle_stop_success": int(oracle_succ),
        "oracle_stop_spl": round(oracle_spl, 6),
        "final_geo": round(float(final_geo), 4),
        "min_geo": round(float(min_geo), 4),
        "path_length": round(float(path_length), 4),
        "collisions": int(collisions),
        "premature_stop": int(premature_stop),
        "steps": int(steps),
        "vlm_calls": int(vlm_calls),
        "skipped_steps": int(skipped_steps),
        "intervened_steps": int(intervened_steps),
        "intervention_rate": round(float(intervened_steps) / max(steps, 1), 4),
        "mean_step_latency_s": round(float(np.mean(step_latencies)) if step_latencies else 0.0, 5),
    }


def aggregate_group_metrics(episodes_list, peak_vram_gb):
    if not episodes_list:
        return {}
    n = len(episodes_list)
    total_steps = sum(r["steps"] for r in episodes_list)
    total_interv = sum(r["intervened_steps"] for r in episodes_list)
    return {
        "num_episodes": n,
        "autonomous_sr_pct": round(100.0 * float(np.mean([r["autonomous_success"] for r in episodes_list])), 2),
        "autonomous_spl_pct": round(100.0 * float(np.mean([r["autonomous_spl"] for r in episodes_list])), 2),
        "oracle_stop_sr_pct": round(100.0 * float(np.mean([r["oracle_stop_success"] for r in episodes_list])), 2),
        "oracle_stop_spl_pct": round(100.0 * float(np.mean([r["oracle_stop_spl"] for r in episodes_list])), 2),
        "mean_final_dist_m": round(float(np.mean([r["final_geo"] for r in episodes_list])), 3),
        "mean_min_dist_m": round(float(np.mean([r["min_geo"] for r in episodes_list])), 3),
        "collisions_per_ep": round(float(np.mean([r["collisions"] for r in episodes_list])), 3),
        "premature_stop_pct": round(100.0 * float(np.mean([r["premature_stop"] for r in episodes_list])), 2),
        "avg_latency_s": round(float(np.mean([r["mean_step_latency_s"] for r in episodes_list])), 4),
        "peak_vram_gb": round(float(peak_vram_gb), 2),
        "harness_intervention_pct": round(100.0 * total_interv / max(total_steps, 1), 2),
        "total_skip_count": int(sum(r["skipped_steps"] for r in episodes_list)),
        "vlm_calls_per_ep": round(float(np.mean([r["vlm_calls"] for r in episodes_list])), 2),
        "steps_per_ep": round(float(np.mean([r["steps"] for r in episodes_list])), 2),
    }
