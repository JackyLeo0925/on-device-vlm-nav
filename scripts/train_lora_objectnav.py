"""Stage 3 (v5 ObjectNav): Qwen2.5-VL-3B LoRA distillation + merge_and_unload() verification."""
import argparse
import csv
import json
import os
import random
import time
import numpy as np
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
MODEL_3B = os.path.join(ROOT, "models", "Qwen2.5-VL-3B-Instruct")
OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path, oversample_stop=3):
    items = [json.loads(line) for line in open(path) if line.strip()]
    if oversample_stop > 1:
        extra = [x for x in items if x["label"] == "0"] * (oversample_stop - 1)
        items.extend(extra)
    return items


def encode_sample(proc, sample, device):
    img = Image.open(sample["image"]).convert("RGB")
    msgs_prompt = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": sample["prompt"]},
    ]}]
    msgs_full = msgs_prompt + [{"role": "assistant", "content": [{"type": "text", "text": sample["label"]}]}]
    prompt_text = proc.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    full_text = proc.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)

    prompt_inp = proc(text=[prompt_text], images=[img], return_tensors="pt")
    full_inp = proc(text=[full_text], images=[img], return_tensors="pt")
    prompt_len = prompt_inp["input_ids"].shape[1]

    labels = full_inp["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inp["labels"] = labels
    return {k: v.to(device) for k, v in full_inp.items()}, prompt_len


@torch.no_grad()
def evaluate_val(model, proc, val_items, device):
    model.eval()
    losses = []
    correct, total = 0, 0
    stop_ok, stop_tot = 0, 0
    for s in val_items:
        batch, plen = encode_sample(proc, s, device)
        out = model(**batch)
        losses.append(float(out.loss.item()))
        pred_id = int(out.logits[0, plen - 1].argmax().item())
        gold_id = int(batch["input_ids"][0, plen].item())
        ok = (pred_id == gold_id)
        correct += int(ok)
        total += 1
        if s["label"] == "0":
            stop_ok += int(ok)
            stop_tot += 1
    model.train()
    return (
        float(np.mean(losses)),
        round(100.0 * correct / max(total, 1), 2),
        round(100.0 * stop_ok / max(stop_tot, 1), 2),
    )


@torch.no_grad()
def verify_merge_and_unload(model_dir, lora_dir, val_items, device, n_steps=20):
    """Verify action agreement & latency before vs after merge_and_unload() on the first n_steps Val frames."""
    proc = AutoProcessor.from_pretrained(model_dir)
    subset = val_items[:min(n_steps, len(val_items))]

    def run_pass(merged):
        torch.cuda.reset_peak_memory_stats(device)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device)
        m = PeftModel.from_pretrained(base, lora_dir)
        if merged:
            m = m.merge_and_unload()
        m.eval()
        preds, lats = [], []
        for s in subset:
            img = Image.open(s["image"]).convert("RGB")
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": s["prompt"]},
            ]}]
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=[img], return_tensors="pt").to(device)
            torch.cuda.synchronize(device)
            t0 = time.time()
            out = m.generate(**inp, max_new_tokens=6, do_sample=False)
            torch.cuda.synchronize(device)
            lats.append(time.time() - t0)
            ans = proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            preds.append(ans)
        vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        del m, base
        torch.cuda.empty_cache()
        return preds, float(np.mean(lats)), round(vram, 2)

    p_unm, lat_unm, vram_unm = run_pass(merged=False)
    p_mrg, lat_mrg, vram_mrg = run_pass(merged=True)
    agree = sum(int(a == b) for a, b in zip(p_unm, p_mrg))
    res = {
        "num_steps_checked": len(subset),
        "agreement_count": agree,
        "agreement_pct": round(100.0 * agree / max(len(subset), 1), 2),
        "unmerged_latency_s": round(lat_unm, 4),
        "merged_latency_s": round(lat_mrg, 4),
        "speedup_pct": round(100.0 * (lat_unm - lat_mrg) / max(lat_unm, 1e-6), 2),
        "unmerged_vram_gb": vram_unm,
        "merged_vram_gb": vram_mrg,
    }
    with open(os.path.join(OUT_V5, "merge_verify_v5.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Merge Verify] Agreement={agree}/{len(subset)} ({res['agreement_pct']}%) | Latency: {lat_unm:.4f}s -> {lat_mrg:.4f}s (-{res['speedup_pct']}%) | VRAM: {vram_mrg:.2f} GB", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--oversample_stop", type=int, default=3)
    ap.add_argument("--eval_every", type=int, default=60)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)

    train_items = load_jsonl(os.path.join(OUT_V5, "train_sft.jsonl"), oversample_stop=args.oversample_stop)
    val_items = load_jsonl(os.path.join(OUT_V5, "val_sft.jsonl"), oversample_stop=1)
    print(f"[Stage 3 ObjNav LoRA] Train={len(train_items)} (oversample_stop={args.oversample_stop}), Val={len(val_items)}", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL_3B)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_3B, dtype=torch.bfloat16, device_map=device)
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    total_opt_steps = (len(train_items) * args.epochs + args.grad_accum - 1) // args.grad_accum
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(10, total_opt_steps // 10), num_training_steps=total_opt_steps)

    ckpt_dir = os.path.join(OUT_V5, "checkpoints", "best_lora_objnav")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_csv = os.path.join(OUT_V5, "lora_training_log_v5.csv")
    log_f = open(log_csv, "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["epoch", "opt_step", "train_loss", "val_loss", "val_acc_pct", "val_stop_acc_pct", "lr", "elapsed_s"])

    t_start = time.time()
    best_val_loss = float("inf")
    best_meta = {}
    opt_step = 0
    running_losses = []

    init_vl, init_va, init_vs = evaluate_val(model, proc, val_items, device)
    print(f"  [Step 0] val_loss={init_vl:.4f} val_acc={init_va:.1f}% val_stop_acc={init_vs:.1f}%", flush=True)
    writer.writerow([0, 0, "", round(init_vl, 5), init_va, init_vs, 0.0, round(time.time() - t_start, 1)])
    log_f.flush()

    model.train()
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(train_items)
        optim.zero_grad()
        for idx, sample in enumerate(train_items):
            batch, _ = encode_sample(proc, sample, device)
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_losses.append(float(loss.item() * args.grad_accum))

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                opt_step += 1

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    tr_l = float(np.mean(running_losses[-args.eval_every * args.grad_accum:]))
                    vl, va, vs = evaluate_val(model, proc, val_items, device)
                    cur_lr = float(sched.get_last_lr()[0])
                    elapsed = round(time.time() - t_start, 1)
                    writer.writerow([epoch, opt_step, round(tr_l, 5), round(vl, 5), va, vs, f"{cur_lr:.2e}", elapsed])
                    log_f.flush()
                    tag = ""
                    if vl < best_val_loss:
                        best_val_loss = vl
                        model.save_pretrained(ckpt_dir)
                        best_meta = {
                            "epoch": epoch, "opt_step": opt_step,
                            "train_loss": round(tr_l, 5), "val_loss": round(vl, 5),
                            "val_acc_pct": va, "val_stop_acc_pct": vs,
                            "elapsed_s": elapsed,
                            "peak_train_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                        }
                        tag = " [BEST SAVED]"
                    print(f"  [Ep {epoch} Step {opt_step}/{total_opt_steps}] tr={tr_l:.4f} val={vl:.4f} acc={va:.1f}% stop={vs:.1f}% ({elapsed}s){tag}", flush=True)

    log_f.close()
    with open(os.path.join(OUT_V5, "lora_best_meta_v5.json"), "w") as f:
        json.dump(best_meta, f, indent=2)
    print("[Stage 3] Training DONE! Best:", best_meta, flush=True)

    # Free training memory and verify merge_and_unload()
    del model, base, optim, sched
    torch.cuda.empty_cache()
    verify_merge_and_unload(MODEL_3B, ckpt_dir, val_items, device, n_steps=20)


if __name__ == "__main__":
    main()
