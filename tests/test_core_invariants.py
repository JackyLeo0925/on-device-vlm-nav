"""Core invariant unit tests for on-device-vlm-nav (geometry, action parser, DPO logprob boundary, scene zero-leakage)."""
import json
import math
import os
import sys
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)

from src.harness import LocalObstacleMemory, depth_to_body_obstacles, RES
from src.vlm_agent import parse_vlm_action


def test_1_depth_world_projection_yaw_invariance():
    """Verify body->world->body obstacle projection preserves clearance across yaw = 0, 90, -90, 180 deg."""
    # Synthetic depth image with a vertical wall 1.5m straight ahead in the center band
    depth = np.full((RES, RES), 4.0, dtype=np.float32)
    depth[180:330, 220:292] = 1.5

    pos = np.array([2.5, 0.0, -1.2], dtype=np.float32)
    ref_clear = None
    for yaw_deg in (0, 90, -90, 180):
        yaw = math.radians(yaw_deg)
        mem = LocalObstacleMemory(max_frames=4)
        clear = mem.update_and_query(depth, pos, yaw)
        # Straight slot (3) must see the wall around ~1.4-1.6m; side slots (1, 5) must remain open (>2.5m)
        assert 1.2 < clear[3] < 1.8, f"yaw={yaw_deg}: unexpected center clearance {clear[3]}"
        assert clear[1] > 2.5 and clear[5] > 2.5, f"yaw={yaw_deg}: side slots unexpectedly blocked {clear}"
        if ref_clear is None:
            ref_clear = clear
        else:
            for sid in (1, 2, 3, 4, 5):
                assert abs(clear[sid] - ref_clear[sid]) < 1e-4, (
                    f"yaw={yaw_deg} slot={sid} mismatch: {clear[sid]} vs {ref_clear[sid]}"
                )

        # Also check explicit world coordinate sign of a point directly ahead (xb=0, zb=1.5)
        cy, sy = math.cos(yaw), math.sin(yaw)
        xb, zb = 0.0, 1.5
        xw = pos[0] + xb * cy - zb * sy
        zw = pos[2] - xb * sy - zb * cy
        dx, dz = xw - pos[0], zw - pos[2]
        # Inverse transform must recover (xb, zb) identically
        x_back = dx * cy - dz * sy
        z_back = -dx * sy - dz * cy
        assert abs(x_back - xb) < 1e-6 and abs(z_back - zb) < 1e-6
    print("[PASS] test_1_depth_world_projection_yaw_invariance")


def test_2_strict_single_digit_action_parser():
    """Verify parse_vlm_action rejects multi-digit numbers like '10' while accepting valid single digits."""
    valid = [0, 1, 2, 3, 4, 5]
    # Multi-digit strings MUST NOT match '1' inside '10' or '2' inside '20'
    act_10, ok_10 = parse_vlm_action("10", valid)
    assert not ok_10 and act_10 == 3, f"'10' misparsed as ({act_10}, {ok_10})"
    act_20, ok_20 = parse_vlm_action("distance 20m", valid)
    assert not ok_20 and act_20 == 3, f"'20' misparsed as ({act_20}, {ok_20})"
    # Valid single-digit replies
    assert parse_vlm_action("0", valid) == (0, True)
    assert parse_vlm_action("Option 4.", valid) == (4, True)
    assert parse_vlm_action("  2  ", valid) == (2, True)
    # Invalid digit falls back safely to straightest available slot
    act_inv, ok_inv = parse_vlm_action("9", [0, 1, 2, 4, 5])
    assert not ok_inv and act_inv in (2, 4)
    print("[PASS] test_2_strict_single_digit_action_parser")


def test_3_dpo_seq_logprob_token_boundary():
    """Verify seq_logprob scores strictly the 2 response tokens (digit + <|im_end|>) with exact causal shift."""
    import torch
    import torch.nn.functional as F
    from scripts.train_dpo_v6 import seq_logprob

    class DummyModel:
        def __init__(self, logits):
            self._logits = logits
        def __call__(self, **kwargs):
            return type("Out", (), {"logits": self._logits})()

    vocab = 16
    plen = 5
    # Sequence: 5 prompt tokens + [digit=7, im_end=15] + extra trailing token 9 (must be ignored!)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 7, 15, 9]], dtype=torch.long)
    logits = torch.zeros((1, 8, vocab), dtype=torch.float32)
    logits[0, plen - 1, 7] = 3.0   # predicts token at index plen (digit=7)
    logits[0, plen, 15] = 4.0      # predicts token at index plen+1 (<|im_end|>=15)
    logits[0, plen + 1, 9] = -50.0 # token beyond plen+2 MUST NOT affect score

    lp = seq_logprob(DummyModel(logits), {"input_ids": input_ids}, plen)
    exp1 = F.log_softmax(logits[0, plen - 1], dim=-1)[7]
    exp2 = F.log_softmax(logits[0, plen], dim=-1)[15]
    expected = exp1 + exp2
    assert abs(float(lp.item()) - float(expected.item())) < 1e-6, (
        f"seq_logprob boundary mismatch: got {lp.item()} vs expected {expected.item()}"
    )
    print("[PASS] test_3_dpo_seq_logprob_token_boundary")


def test_4_zero_leakage_scene_splits():
    """Verify strict scene-disjointness (Train ∩ Val = ∅, Train ∩ Test = ∅, Val ∩ Test = ∅)."""
    split_candidates = [
        os.path.join(ROOT, "configs", "scene_splits.json"),
        os.path.join(ROOT, "results", "v4_lora", "splits", "scene_splits.json"),
    ]
    split_path = next((p for p in split_candidates if os.path.exists(p)), None)
    assert split_path is not None, f"scene_splits.json not found in {split_candidates}"
    sp = json.load(open(split_path))
    tr = set(sp["train_scenes"])
    va = set(sp["val_scenes"])
    te = set(sp.get("unseen_test_scenes", sp.get("test_scenes", [])))
    assert len(tr) == 45 and len(va) == 15 and len(te) == 30, f"Unexpected split sizes: {len(tr)}/{len(va)}/{len(te)}"
    assert len(tr & va) == 0, f"Train ∩ Val leakage: {tr & va}"
    assert len(tr & te) == 0, f"Train ∩ Test leakage: {tr & te}"
    assert len(va & te) == 0, f"Val ∩ Test leakage: {va & te}"

    # If v6 online DPO mining JSONLs exist locally, verify zero overlap with Test scenes as well
    for rel in ("results/v6_online_dpo/r1_train_dpo.jsonl", "results/v6_online_dpo/r2_replay_train_dpo.jsonl"):
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            mined_scenes = {json.loads(line)["scene_id"] for line in open(p) if line.strip() and "scene_id" in json.loads(line)}
            assert len(mined_scenes & te) == 0, f"Leakage in {rel}: {mined_scenes & te}"
    print("[PASS] test_4_zero_leakage_scene_splits")


if __name__ == "__main__":
    test_1_depth_world_projection_yaw_invariance()
    test_2_strict_single_digit_action_parser()
    test_3_dpo_seq_logprob_token_boundary()
    test_4_zero_leakage_scene_splits()
    print("ALL 4 CORE INVARIANT TESTS PASSED.")
