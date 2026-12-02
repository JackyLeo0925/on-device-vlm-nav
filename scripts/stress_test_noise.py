"""Run depth-noise stress test (sigma=0.05m + 10% dropout) on G0, G3, G4."""
import subprocess, sys
for g in ["G0_geom_baseline", "G3_7B_harness", "G4_3B_harness_lora"]:
    subprocess.check_call([sys.executable, "scripts/evaluate_v4.py", "--group", g, "--noise"])
