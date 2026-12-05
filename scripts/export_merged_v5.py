"""v6 Step 0: Export v5 best_lora_objnav merged via merge_and_unload() as the standalone Round-1 reference base model."""
import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
BASE_3B = os.path.join(ROOT, "models", "Qwen2.5-VL-3B-Instruct")
LORA_V5 = os.path.join(ROOT, "results", "v5_objectnav", "checkpoints", "best_lora_objnav")
OUT_DIR = os.path.join(ROOT, "results", "v6_online_dpo", "models", "sft_v5_merged")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[Export v5 Merged] Loading {BASE_3B} + {LORA_V5} ...", flush=True)
    proc = AutoProcessor.from_pretrained(BASE_3B)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE_3B, dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base, LORA_V5)
    merged = model.merge_and_unload()
    merged.save_pretrained(OUT_DIR)
    proc.save_pretrained(OUT_DIR)

    # Quick sanity check on chat template response token slice
    msgs_p = [{"role": "user", "content": [{"type": "text", "text": "Options:\n0: stop\nReply with ONLY the single option digit."}]}]
    msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": "0"}]}]
    tp = proc.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    tf = proc.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    ip = proc(text=[tp], return_tensors="pt")["input_ids"][0]
    ifull = proc(text=[tf], return_tensors="pt")["input_ids"][0]
    print(f"[Sanity] prompt_len={len(ip)}, full_len={len(ifull)}, suffix_ids={ifull[len(ip):].tolist()}, decoded_suffix={ [proc.decode([tid]) for tid in ifull[len(ip):].tolist()] }", flush=True)
    print(f"[Export v5 Merged] Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
