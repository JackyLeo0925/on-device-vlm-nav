"""v6 Step 2: Memory-efficient Weighted Step-DPO + NLL Anchor with pre-computed reference log-probs & merge_and_unload()."""
import argparse
import csv
import gc
import json
import os
import random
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


def encode_pair_side(proc, img, prompt, answer_str, device):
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


def seq_logprob(model, batch, plen):
    """Exact log pi(y | x) summed over assistant response tokens (digit + <|im_end|>)."""
    out = model(**batch)
    # Score digit + <|im_end|> (first 2 response tokens) in fp32 for numerical stability
    end_idx = min(batch["input_ids"].shape[1], plen + 2)
    shift_logits = out.logits[0, plen - 1 : end_idx - 1, :].float()
    shift_labels = batch["input_ids"][0, plen:end_idx]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum()


@torch.no_grad()
def precompute_ref_logprobs(ref_model_dir, proc, items, device, tag):
    print(f"[DPO Precompute-{tag}] Loading reference model {ref_model_dir} on {device} ...", flush=True)
    ref = Qwen2_5_VLForConditionalGeneration.from_pretrained(ref_model_dir, dtype=torch.bfloat16, device_map=device)
    ref.eval()
    for i, it in enumerate(items):
        img = Image.open(it["image"]).convert("RGB")
        bw, pw = encode_pair_side(proc, img, it["prompt"], it["y_chosen"], device)
        bl, pl = encode_pair_side(proc, img, it["prompt"], it["y_rejected"], device)
        it["ref_logp_w"] = float(seq_logprob(ref, bw, pw).item())
        it["ref_logp_l"] = float(seq_logprob(ref, bl, pl).item())
    vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    print(f"[DPO Precompute-{tag}] Done {len(items)} pairs (ref VRAM={vram:.2f} GB). Releasing ref model...", flush=True)
    del ref
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_dpo_val(model, proc, val_items, beta, nll_coef, device):
    model.eval()
    losses, margins = [], []
    pref_ok, raw_ok = 0, 0
    for it in val_items:
        img = Image.open(it["image"]).convert("RGB")
        bw, pw = encode_pair_side(proc, img, it["prompt"], it["y_chosen"], device)
        bl, pl = encode_pair_side(proc, img, it["prompt"], it["y_rejected"], device)
        pi_w = seq_logprob(model, bw, pw)
        pi_l = seq_logprob(model, bl, pl)
        diff = (pi_w - it["ref_logp_w"]) - (pi_l - it["ref_logp_l"])
        w_i = float(it.get("weight", 1.0))
        loss = w_i * (-F.logsigmoid(beta * diff) + nll_coef * (-pi_w))
        losses.append(float(loss.item()))
        margins.append(float((beta * diff).item()))
        pref_ok += int(float(diff.item()) > 0.0)
        raw_ok += int(float(pi_w.item()) > float(pi_l.item()))
    model.train()
    n = max(len(val_items), 1)
    return (
        float(np.mean(losses)),
        round(100.0 * pref_ok / n, 2),
        round(100.0 * raw_ok / n, 2),
        round(float(np.mean(margins)), 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_model_dir", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--ckpt_lora_dir", required=True)
    ap.add_argument("--out_merged_dir", required=True)
    ap.add_argument("--log_csv", required=True)
    ap.add_argument("--meta_json", required=True)
    ap.add_argument("--uniform_weight", action="store_true", help="Force w_i=1.0 (for O5_offline_dpo control)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll_coef", type=float, default=0.1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=15)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)

    train_items = [json.loads(line) for line in open(args.train_jsonl) if line.strip()]
    val_items = [json.loads(line) for line in open(args.val_jsonl) if line.strip()]
    if args.uniform_weight:
        for it in train_items + val_items:
            it["weight"] = 1.0

    proc = AutoProcessor.from_pretrained(args.ref_model_dir)
    precompute_ref_logprobs(args.ref_model_dir, proc, train_items, device, "train")
    precompute_ref_logprobs(args.ref_model_dir, proc, val_items, device, "val")

    torch.cuda.reset_peak_memory_stats(args.gpu)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.ref_model_dir, dtype=torch.bfloat16, device_map=device)
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    total_opt_steps = max(1, (len(train_items) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=max(4, total_opt_steps // 8), num_training_steps=total_opt_steps)

    os.makedirs(args.ckpt_lora_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    log_f = open(args.log_csv, "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["epoch", "opt_step", "train_loss", "val_loss", "val_pref_acc_pct", "val_raw_acc_pct", "mean_margin", "lr", "elapsed_s"])

    t0 = time.time()
    init_vl, init_pa, init_ra, init_mg = evaluate_dpo_val(model, proc, val_items, args.beta, args.nll_coef, device)
    print(f"  [Step 0] val_loss={init_vl:.4f} pref_acc={init_pa:.1f}% raw_acc={init_ra:.1f}% margin={init_mg:.4f}", flush=True)
    writer.writerow([0, 0, "", round(init_vl, 5), init_pa, init_ra, init_mg, 0.0, round(time.time() - t0, 1)])
    log_f.flush()

    best_score = (-1.0, -1.0, -float("inf"))  # (val_raw_acc_pct, val_pref_acc_pct, -val_loss)
    best_meta = {}
    opt_step = 0
    running_losses = []

    model.train()
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(train_items)
        optim.zero_grad()
        for idx, it in enumerate(train_items):
            img = Image.open(it["image"]).convert("RGB")
            bw, pw = encode_pair_side(proc, img, it["prompt"], it["y_chosen"], device)
            bl, pl = encode_pair_side(proc, img, it["prompt"], it["y_rejected"], device)
            pi_w = seq_logprob(model, bw, pw)
            pi_l = seq_logprob(model, bl, pl)
            diff = (pi_w - it["ref_logp_w"]) - (pi_l - it["ref_logp_l"])
            w_i = float(it.get("weight", 1.0))
            step_loss = w_i * (-F.logsigmoid(args.beta * diff) + args.nll_coef * (-pi_w))
            (step_loss / args.grad_accum).backward()
            running_losses.append(float(step_loss.item()))

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad()
                opt_step += 1

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps or (idx + 1) == len(train_items):
                    tr_l = float(np.mean(running_losses[-args.eval_every * args.grad_accum:]))
                    vl, pa, ra, mg = evaluate_dpo_val(model, proc, val_items, args.beta, args.nll_coef, device)
                    cur_lr = float(sched.get_last_lr()[0])
                    el = round(time.time() - t0, 1)
                    writer.writerow([epoch, opt_step, round(tr_l, 5), round(vl, 5), pa, ra, mg, f"{cur_lr:.2e}", el])
                    log_f.flush()
                    cand_score = (ra, pa, -vl)
                    tag = ""
                    if cand_score > best_score:
                        best_score = cand_score
                        model.save_pretrained(args.ckpt_lora_dir)
                        best_meta = {
                            "epoch": epoch,
                            "opt_step": opt_step,
                            "total_opt_steps": total_opt_steps,
                            "train_pairs": len(train_items),
                            "val_pairs": len(val_items),
                            "train_loss": round(tr_l, 5),
                            "val_loss": round(vl, 5),
                            "val_pref_acc_pct": pa,
                            "val_raw_acc_pct": ra,
                            "mean_margin": mg,
                            "peak_train_vram_gb": round(float(torch.cuda.max_memory_allocated(args.gpu) / (1024 ** 3)), 2),
                            "elapsed_s": el,
                        }
                        tag = " [BEST SAVED]"
                    print(f"  [Ep {epoch} Step {opt_step}/{total_opt_steps}] tr={tr_l:.4f} val={vl:.4f} pref={pa:.1f}% raw={ra:.1f}% mg={mg:+.3f} ({el}s){tag}", flush=True)

    log_f.close()
    with open(args.meta_json, "w") as f:
        json.dump(best_meta, f, indent=2)
    print(f"[DPO Train DONE] Best meta: {best_meta}", flush=True)

    # Free training graph and export merged standalone model via merge_and_unload()
    del model, base, optim, sched
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[DPO Merge] Merging {args.ckpt_lora_dir} into {args.ref_model_dir} -> {args.out_merged_dir}", flush=True)
    os.makedirs(args.out_merged_dir, exist_ok=True)
    m_base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.ref_model_dir, dtype=torch.bfloat16, device_map=device)
    m_peft = PeftModel.from_pretrained(m_base, args.ckpt_lora_dir)
    merged = m_peft.merge_and_unload()
    merged.save_pretrained(args.out_merged_dir)
    proc.save_pretrained(args.out_merged_dir)
    print(f"[DPO Merge DONE] Standalone merged checkpoint saved to {args.out_merged_dir}", flush=True)


if __name__ == "__main__":
    main()
