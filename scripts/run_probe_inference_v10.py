"""v10 Part A2: Extract exact P(STOP | x) over valid discrete actions for 6 merged models on fixed_probe_states.jsonl."""
import argparse
import csv
import gc
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V8 = os.path.join(ROOT, "results", "v8_ablations_hm3d250")
OUT_V10 = os.path.join(ROOT, "results", "v10_mechanism_stats")

MODEL_MAP = {
    "O4_sft_v5": os.path.join(OUT_V6, "models", "sft_v5_merged"),
    "O5_offline_dpo": os.path.join(OUT_V6, "models", "o5_offline_dpo_merged"),
    "O6_online_dpo_r1": os.path.join(OUT_V6, "models", "o6_online_dpo_r1_merged"),
    "O7_online_dpo_r2": os.path.join(OUT_V6, "models", "o7_online_dpo_r2_merged"),
    "O7a_r2_noreplay": os.path.join(OUT_V6, "models", "o7a_r2_noreplay_merged"),
    "A1_no_nll_anchor": os.path.join(OUT_V8, "models", "a1_no_nll_merged"),
}


@torch.no_grad()
def eval_model_on_probes(model_name, model_dir, states, gpu=0):
    device = f"cuda:{gpu}"
    torch.cuda.set_device(gpu)
    t0 = time.time()
    print(f"[Probe Infer] Loading {model_name} on {device} ...", flush=True)
    proc = AutoProcessor.from_pretrained(model_dir)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device).eval()

    # Pre-resolve single-token IDs for digits "0".."7"
    digit_tok = {}
    for d in range(8):
        ids = proc.tokenizer.encode(str(d), add_special_tokens=False)
        assert len(ids) == 1, f"Digit {d} encoded to multiple tokens: {ids}"
        digit_tok[d] = ids[0]

    rows = []
    for i, st in enumerate(states):
        img = Image.open(st["image_path"]).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": st["prompt"]},
        ]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to(device)
        out = model(**inp)
        last_logits = out.logits[0, -1, :].float()

        valid = st["valid_actions"]
        v_ids = [digit_tok[a] for a in valid]
        v_logits = last_logits[v_ids]
        v_probs = F.softmax(v_logits, dim=-1).cpu().numpy()

        idx_0 = valid.index(0)
        p_stop = float(v_probs[idx_0])
        pred_idx = int(np.argmax(v_probs))
        pred_action = int(valid[pred_idx])
        pred_stop = int(pred_action == 0)

        rows.append({
            "model": model_name,
            "state_id": st["state_id"],
            "episode_id": st["episode_id"],
            "category": st["category"],
            "geodesic_dist": st["geodesic_dist"],
            "dist_bin": st["dist_bin"],
            "is_success_zone": st["is_success_zone"],
            "y_true_stop": st["y_true_stop"],
            "p_stop": round(p_stop, 6),
            "pred_action": pred_action,
            "pred_stop": pred_stop,
        })
        if (i + 1) % 150 == 0 or (i + 1) == len(states):
            print(f"  [{model_name}] {i+1}/{len(states)} ({time.time()-t0:.1f}s)", flush=True)

    out_part = os.path.join(OUT_V10, f"probe_part_{model_name}.csv")
    with open(out_part, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Probe Infer DONE] {model_name} -> {out_part} ({time.time()-t0:.1f}s)", flush=True)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    states = [json.loads(line) for line in open(os.path.join(OUT_V10, "fixed_probe_states.jsonl")) if line.strip()]
    for m in args.models:
        eval_model_on_probes(m, MODEL_MAP[m], states, gpu=args.gpu)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
