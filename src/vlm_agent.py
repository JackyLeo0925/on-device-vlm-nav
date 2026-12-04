"""Qwen2.5-VL agent wrapper (base or +PEFT LoRA) with unified prompts (no oracle arrival cues) & greedy decoding."""
import re
import time
from .harness import SLOT_ANGLES

SLOT_DESC = {
    1: "turn left 40 deg and move forward 0.5 m",
    2: "turn left 20 deg and move forward 0.5 m",
    3: "move forward 0.5 m straight",
    4: "turn right 20 deg and move forward 0.5 m",
    5: "turn right 40 deg and move forward 0.5 m",
}


class VLMAgent:
    def __init__(self, model_dir, lora_dir=None, device="cuda:0", merge_lora=False):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        self.torch = torch
        self.device = device
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map=device
        )
        if lora_dir:
            from peft import PeftModel
            base = PeftModel.from_pretrained(base, lora_dir)
            if merge_lora:
                base = base.merge_and_unload()
        self.model = base.eval()
        self.proc = AutoProcessor.from_pretrained(model_dir)

    def ask(self, rgb, prompt, max_new_tokens=6):
        from PIL import Image
        img = Image.fromarray(rgb)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
        self.torch.cuda.synchronize()
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        self.torch.cuda.synchronize()
        dt = time.time() - t0
        ans = self.proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        return ans, dt

    def peak_vram_gb(self):
        return float(self.torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))


def primary_slot_for_angle(ang):
    if ang > 30:
        return 1, "left"
    if ang > 12:
        return 2, "slightly left"
    if ang >= -12:
        return 3, "straight ahead"
    if ang >= -30:
        return 4, "slightly right"
    return 5, "right"


def detour_semantic_hint(ang, avail_slots):
    pslot, dir_words = primary_slot_for_angle(ang)
    if not avail_slots:
        return ("Spatial guidance: All forward slots 1-5 are blocked by walls/obstacles (red X). "
                "Use escape turn 6 (left 60 deg) or 7 (right 60 deg) shown on screen to face an open passage; "
                "do NOT choose 0 unless goal distance is already under 1.0 m.")
    if pslot in avail_slots:
        return (f"Spatial guidance: If distance >= 1.00 m, direct bearing ({dir_words}) aligns with open green slot {pslot}; "
                f"if distance < 1.00 m, choose 0.")
    avail_str = ", ".join(str(s) for s in avail_slots)
    return (f"Spatial guidance: If distance >= 1.00 m, direct bearing ({dir_words}, slot {pslot}) is BLOCKED (red X), "
            f"so detour via open green slots [{avail_str}] toward a doorway or open corridor; if distance < 1.00 m, choose 0.")


def build_vlm_prompt(use_harness, dist_e, ang, clear, avail_slots, masked_slots, spinning):
    # 100% identical raw PointGoal sensor & stopping rule across ALL VLM groups
    lines = [
        "You are an indoor mobile robot viewing from your front camera.",
        f"Goal sensor: distance = {dist_e:.2f} m, bearing = {ang:+.0f} deg (+ is left, - is right). "
        f"Rule: choose 0 (stop) ONLY when distance < 1.00 m.",
    ]
    if use_harness:
        lines.append("Visual markers: fixed slots 1=L40, 2=L20, 3=Straight, 4=R20, 5=R40; green circle = collision-free, red X = blocked.")
        lines.append(detour_semantic_hint(ang, avail_slots))
        if masked_slots or spinning:
            note = "Odometry memory:"
            if masked_slots:
                note += f" slots {masked_slots} revisit recent cells and are disabled."
            if spinning:
                note += " Recent motion looped in place; pick a clear forward slot to make progress."
            lines.append(note)

    lines.append("Options:")
    lines.append("0: stop (only when goal distance < 1.00 m)")
    if not use_harness:
        valid = [0, 1, 2, 3, 4, 5]
        for s in (1, 2, 3, 4, 5):
            lines.append(f"{s}: {SLOT_DESC[s]}")
    else:
        valid = [0] + list(avail_slots)
        if avail_slots:
            for s in avail_slots:
                lines.append(f"{s}: {SLOT_DESC[s]} (free {min(clear[s], 4.5):.1f} m)")
        else:
            valid.extend([6, 7])
            lines.append("6: rotate left 60 deg in place (escape blocked view)")
            lines.append("7: rotate right 60 deg in place (escape blocked view)")

    lines.append("Reply with ONLY the single option digit.")
    return "\n".join(lines), valid


def parse_vlm_action(raw, valid_ids):
    m = re.search(r"\b(\d)\b", raw) or re.search(r"(\d)", raw)
    if m:
        val = int(m.group(1))
        if val in valid_ids:
            return val, True
    moves = [v for v in valid_ids if v in (1, 2, 3, 4, 5)]
    if moves:
        return min(moves, key=lambda s: abs(SLOT_ANGLES[s])), False
    return (6 if 6 in valid_ids else valid_ids[0]), False
