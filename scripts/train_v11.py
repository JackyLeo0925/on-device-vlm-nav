"""v11 Unified Trainer supporting:
  - mode='dpo'       : Weighted Step-DPO + Chosen-Action NLL (Parts B, C1, D)
  - mode='online_sft': Pure supervised NLL on y_chosen only (DAgger / Online SFT, Part A)
  - mode='dpo_kl'    : Weighted Step-DPO + Reference-KL over valid discrete action distribution (Part C2)
Uses identical LoRA (r=16, alpha=32, bf16), AdamW, cosine schedule, and merge_and_unload().
"""
import argparse
import csv
import gc
import json
import os
import random
import re
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_valid_actions(prompt):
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
    return valid if valid else [0, 1, 2, 3, 4, 5]


def encode_side(proc, img, prompt, answer_str, device):
    msgs_p = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": prompt},
    ]}]
    msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": str(answer_str)}]}]
    tp = proc.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    tf = proc.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_inp = proc(text=[tp], images=[img], return_tensors="pt")
    f_inp = proc(text=[tf], images=[img], return_tensors="pt")
    plen = p_inp["input_ids"].shape[1]
    return {k: v.to(device) for k, v in f_inp.items()}, plen


def seq_logprob_and_first_logits(model, batch, plen):
    """Return exact 2-token response logprob AND first-token logits (at plen-1) for KL."""
    out = model(**batch)
    end_idx = min(batch["input_ids"].shape[1], plen + 2)
    shift_logits = out.logits[0, plen - 1 : end_idx - 1, :].float()
    shift_labels = batch["input_ids"][0, plen:end_idx]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), out.logits[0, plen - 1, :].float()


@torch.no_grad()
def precompute_ref(ref_model_dir, proc, items, device, tag, need_kl=False, digit_tok=None):
    print(f"[v11 Precompute-{tag}] Loading ref {ref_model_dir} on {device} ...", flush=True)
    ref = Qwen2_5_VLForConditionalGeneration.from_pretrained(ref_model_dir, dtype=torch.bfloat16, device_map=device).eval()
    for it in items:
        img = Image.open(it["image"]).convert("RGB")
        bw, pw = encode_side(proc, img, it["prompt"], it["y_chosen"], device)
        bl, pl = encode_side(proc, img, it["prompt"], it["y_rejected"], device)
        rw, first_logits = seq_logprob_and_first_logits(ref, bw, pw)
        rl, _ = seq_logprob_and_first_logits(ref, bl, pl)
        it["ref_logp_w"] = float(rw.item())
        it["ref_logp_l"] = float(rl.item())
        if need_kl:
            v_acts = parse_valid_actions(it["prompt"])
            v_ids = [digit_tok[a] for a in v_acts]
            ref_logp_dist = F.log_softmax(first_logits[v_ids], dim=-1).cpu().tolist()
            it["valid_tok_ids"] = v_ids
            it["ref_valid_logp"] = ref_logp_dist
    del ref
    gc.collect()
    torch.cuda.empty_cache()


def compute_item_loss(model, proc, it, mode, beta, nll_coef, kl_coef, device):
    img = Image.open(it["image"]).convert("RGB")
    bw, pw = encode_side(proc, img, it["prompt"], it["y_chosen"], device)
    pi_w, first_logits = seq_logprob_and_first_logits(model, bw, pw)
    w_i = float(it.get("weight", 1.0))

    if mode == "online_sft":
        loss = -pi_w
        return loss, 0.0, 0, 0

    bl, pl = encode_side(proc, img, it["prompt"], it["y_rejected"], device)
    pi_l, _ = seq_logprob_and_first_logits(model, bl, pl)
    diff = (pi_w - it["ref_logp_w"]) - (pi_l - it["ref_logp_l"])

    if mode == "dpo":
        loss = w_i * (-F.logsigmoid(beta * diff) + nll_coef * (-pi_w))
    elif mode == "dpo_kl":
        v_ids = it["valid_tok_ids"]
        pi_logp = F.log_softmax(first_logits[v_ids], dim=-1)
        pi_prob = pi_logp.exp()
        ref_logp = torch.tensor(it["ref_valid_logp"], dtype=torch.float32, device=device)
        kl = (pi_prob * (pi_logp - ref_logp)).sum()
        loss = w_i * (-F.logsigmoid(beta * diff) + kl_coef * kl)
    else:
        raise ValueError(mode)

    return loss, float((beta * diff).item()), int(float(diff.item()) > 0.0), int(float(pi_w.item()) > float(pi_l.item()))


@torch.no_grad()
def eval_val(model, proc, val_items, mode, beta, nll_coef, kl_coef, device):
    model.eval()
    losses, margins = [], []
    pref_ok, raw_ok = 0, 0
    for it in val_items:
        loss, mg, po, ro = compute_item_loss(model, proc, it, mode, beta, nll_coef, kl_coef, device)
        losses.append(float(loss.item()))
        margins.append(mg)
        pref_ok += po
        raw_ok += ro
    model.train()
    n = max(len(val_items), 1)
    return float(np.mean(losses)), round(100.0 * pref_ok / n, 2), round(100.0 * raw_ok / n, 2), round(float(np.mean(margins)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dpo", "online_sft", "dpo_kl"], default="dpo")
    ap.add_argument("--ref_model_dir", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--ckpt_lora_dir", required=True)
    ap.add_argument("--out_merged_dir", required=True)
    ap.add_argument("--log_csv", required=True)
    ap.add_argument("--meta_json", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll_coef", type=float, default=0.1)
    ap.add_argument("--kl_coef", type=float, default=0.1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(os.path.join(args.out_merged_dir, "config.json")):
        print(f"[v11 Train] {args.out_merged_dir} already exists, skipping.", flush=True)
        return

    set_seed(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)

    train_items = [json.loads(line) for line in open(args.train_jsonl) if line.strip()]
    val_items = [json.loads(line) for line in open(args.val_jsonl) if line.strip()]
    proc = AutoProcessor.from_pretrained(args.ref_model_dir)
    digit_tok = {d: proc.tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(8)}

    if args.mode in ("dpo", "dpo_kl"):
        precompute_ref(args.ref_model_dir, proc, train_items, device, "train", need_kl=(args.mode == "dpo_kl"), digit_tok=digit_tok)
        precompute_ref(args.ref_model_dir, proc, val_items, device, "val", need_kl=(args.mode == "dpo_kl"), digit_tok=digit_tok)

    torch.cuda.reset_peak_memory_stats(args.gpu)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.ref_model_dir, dtype=torch.bfloat16, device_map=device)
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    total_opt_steps = max(1, (len(train_items) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(4, total_opt_steps // 8), num_training_steps=total_opt_steps)

    os.makedirs(args.ckpt_lora_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    log_f = open(args.log_csv, "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["epoch", "opt_step", "train_loss", "val_loss", "val_pref_acc_pct", "val_raw_acc_pct", "mean_margin", "lr", "elapsed_s"])

    t0 = time.time()
    init_vl, init_pa, init_ra, init_mg = eval_val(model, proc, val_items, args.mode, args.beta, args.nll_coef, args.kl_coef, device)
    writer.writerow([0, 0, "", round(init_vl, 5), init_pa, init_ra, init_mg, 0.0, round(time.time() - t0, 1)])
    log_f.flush()

    best_score = (-1.0, -1.0, -float("inf")) if args.mode != "online_sft" else (-float("inf"),)
    best_meta = {}
    opt_step = 0
    running_losses = []

    model.train()
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(train_items)
        optim.zero_grad()
        for idx, it in enumerate(train_items):
            loss, _, _, _ = compute_item_loss(model, proc, it, args.mode, args.beta, args.nll_coef, args.kl_coef, device)
            (loss / args.grad_accum).backward()
            running_losses.append(float(loss.item()))

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                opt_step += 1

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps or (idx + 1) == len(train_items):
                    tr_l = float(np.mean(running_losses[-args.eval_every * args.grad_accum:]))
                    vl, pa, ra, mg = eval_val(model, proc, val_items, args.mode, args.beta, args.nll_coef, args.kl_coef, device)
                    cur_lr = float(sched.get_last_lr()[0])
                    el = round(time.time() - t0, 1)
                    writer.writerow([epoch, opt_step, round(tr_l, 5), round(vl, 5), pa, ra, mg, f"{cur_lr:.2e}", el])
                    log_f.flush()
                    cand = (-vl,) if args.mode == "online_sft" else (ra, pa, -vl)
                    if cand > best_score:
                        best_score = cand
                        model.save_pretrained(args.ckpt_lora_dir)
                        best_meta = {
                            "mode": args.mode, "epoch": epoch, "opt_step": opt_step, "total_opt_steps": total_opt_steps,
                            "train_pairs": len(train_items), "val_pairs": len(val_items),
                            "train_loss": round(tr_l, 5), "val_loss": round(vl, 5),
                            "val_pref_acc_pct": pa, "val_raw_acc_pct": ra, "mean_margin": mg,
                            "peak_train_vram_gb": round(float(torch.cuda.max_memory_allocated(args.gpu) / (1024 ** 3)), 2),
                            "elapsed_s": el,
                        }
                    print(f"  [{args.mode} Ep {epoch} St {opt_step}/{total_opt_steps}] tr={tr_l:.4f} val={vl:.4f} pref={pa:.1f}% raw={ra:.1f}% ({el}s)", flush=True)

    log_f.close()
    with open(args.meta_json, "w") as f:
        json.dump(best_meta, f, indent=2)

    del model, base, optim, sched
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(args.out_merged_dir, exist_ok=True)
    m_base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.ref_model_dir, dtype=torch.bfloat16, device_map=device)
    merged = PeftModel.from_pretrained(m_base, args.ckpt_lora_dir).merge_and_unload()
    merged.save_pretrained(args.out_merged_dir)
    proc.save_pretrained(args.out_merged_dir)
    print(f"[v11 Merge DONE] {args.out_merged_dir} | meta={best_meta}", flush=True)


if __name__ == "__main__":
    main()
