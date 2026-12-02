"""Stage 3: Qwen2.5-VL-3B LoRA distillation from filtered 7B+Harness teacher trajectories."""
import argparse, csv, json, math, os, random, time
import numpy as np
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
MODEL_3B = f"{ROOT}/models/Qwen2.5-VL-3B-Instruct"
OUT_V4 = f"{ROOT}/results/v4_lora"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path, oversample_stop=1):
    items = [json.loads(line) for line in open(path) if line.strip()]
    if oversample_stop > 1:
        extra = [x for x in items if x["label"] == "0"] * (oversample_stop - 1)
        items.extend(extra)
    return items


def encode_sample(proc, sample, device):
    img = Image.open(sample["image"]).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": sample["prompt"]},
    ]}]
    prompt_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_txt = prompt_txt + sample["label"] + "<|im_end|>"

    p_inp = proc(text=[prompt_txt], images=[img], return_tensors="pt")
    f_inp = proc(text=[full_txt], images=[img], return_tensors="pt")
    prompt_len = p_inp.input_ids.shape[1]

    labels = f_inp.input_ids.clone()
    labels[:, :prompt_len] = -100
    batch = {k: v.to(device) for k, v in f_inp.items()}
    batch["labels"] = labels.to(device)
    return batch, prompt_len, int(f_inp.input_ids[0, prompt_len].item())


@torch.no_grad()
def evaluate_val(model, proc, val_items, device):
    model.eval()
    losses = []
    correct, stop_total, stop_ok = 0, 0, 0
    for sm in val_items:
        batch, prompt_len, target_tok = encode_sample(proc, sm, device)
        out = model(**batch)
        losses.append(float(out.loss.item()))
        pred_tok = int(out.logits[0, prompt_len - 1].argmax().item())
        hit = int(pred_tok == target_tok)
        correct += hit
        if sm["label"] == "0":
            stop_total += 1
            stop_ok += hit
    model.train()
    return (
        float(np.mean(losses)),
        round(100.0 * correct / max(len(val_items), 1), 2),
        round(100.0 * stop_ok / max(stop_total, 1), 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_every_steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda:0"
    train_items = load_jsonl(f"{OUT_V4}/train_lora.jsonl", oversample_stop=2)
    val_items = load_jsonl(f"{OUT_V4}/val_lora.jsonl", oversample_stop=1)
    print(f"Loaded train={len(train_items)} (with 2x STOP balance), val={len(val_items)}", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL_3B)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_3B, dtype=torch.bfloat16, device_map=device
    )
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    total_opt_steps = math.ceil(len(train_items) * args.epochs / args.grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    ckpt_dir = f"{OUT_V4}/checkpoints/best_lora"
    os.makedirs(ckpt_dir, exist_ok=True)
    log_csv = open(f"{OUT_V4}/lora_training_log.csv", "w", newline="")
    writer = csv.writer(log_csv)
    writer.writerow(["opt_step", "epoch", "train_loss", "val_loss", "val_acc_pct", "val_stop_acc_pct", "lr", "elapsed_s"])

    t0 = time.time()
    val_loss0, val_acc0, val_stop0 = evaluate_val(model, proc, val_items, device)
    print(f"[Init step 0] val_loss={val_loss0:.4f} val_acc={val_acc0}% val_stop_acc={val_stop0}%", flush=True)
    writer.writerow([0, 0.0, "", round(val_loss0, 5), val_acc0, val_stop0, args.lr, round(time.time() - t0, 1)])
    log_csv.flush()

    best_val_loss = val_loss0
    best_meta = {"opt_step": 0, "val_loss": val_loss0, "val_acc_pct": val_acc0, "val_stop_acc_pct": val_stop0}
    model.save_pretrained(ckpt_dir)

    opt_step = 0
    running_losses = []
    rng = random.Random(args.seed)
    model.train()
    optimizer.zero_grad()

    for ep in range(args.epochs):
        epoch_data = list(train_items)
        rng.shuffle(epoch_data)
        for i, sm in enumerate(epoch_data):
            batch, _, _ = encode_sample(proc, sm, device)
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_losses.append(float(out.loss.item()))

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(epoch_data):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % args.eval_every_steps == 0 or (ep == args.epochs - 1 and (i + 1) == len(epoch_data)):
                    tr_l = float(np.mean(running_losses))
                    running_losses = []
                    vl, va, vsa = evaluate_val(model, proc, val_items, device)
                    cur_lr = scheduler.get_last_lr()[0]
                    ep_prog = round(ep + (i + 1) / len(epoch_data), 3)
                    writer.writerow([opt_step, ep_prog, round(tr_l, 5), round(vl, 5), va, vsa, f"{cur_lr:.6e}", round(time.time() - t0, 1)])
                    log_csv.flush()
                    tag = ""
                    if vl < best_val_loss:
                        best_val_loss = vl
                        best_meta = {"opt_step": opt_step, "epoch": ep_prog, "train_loss": round(tr_l, 5),
                                     "val_loss": round(vl, 5), "val_acc_pct": va, "val_stop_acc_pct": vsa}
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"[step {opt_step}/{total_opt_steps} ep {ep_prog}] tr_loss={tr_l:.4f} val_loss={vl:.4f} val_acc={va}% stop_acc={vsa}%{tag}", flush=True)

    log_csv.close()
    best_meta["peak_train_vram_gb"] = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 2)
    json.dump(best_meta, open(f"{OUT_V4}/lora_best_meta.json", "w"), indent=2)
    print("TRAINING COMPLETE. Best checkpoint:", best_meta, flush=True)


if __name__ == "__main__":
    main()
