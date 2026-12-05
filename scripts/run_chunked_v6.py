"""Resilient chunked runner: runs mine_online_failures_v6.py or evaluate_v6_dpo.py in 6-scene subprocess chunks with timeout."""
import subprocess
import sys
import time

PY = sys.executable


def run_until_done(cmd_args, chunk_timeout=240, max_iters=40):
    for it in range(1, max_iters + 1):
        print(f"=== [Chunk {it}] {' '.join(cmd_args)} ===", flush=True)
        try:
            proc = subprocess.run([PY] + cmd_args, capture_output=True, text=True, timeout=chunk_timeout)
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            for line in (proc.stdout or "").splitlines():
                print(line, flush=True)
            if proc.returncode != 0:
                print(f"[Chunk {it}] Non-zero exit ({proc.returncode}):\n{proc.stderr[-800:]}", flush=True)
            if "REMAINING_EPS=0" in out:
                print(f"=== [Completed!] {' '.join(cmd_args)} ===", flush=True)
                return
        except subprocess.TimeoutExpired:
            print(f"[Chunk {it}] Timeout ({chunk_timeout}s) hit — resuming from saved scene checkpoint!", flush=True)
            time.sleep(2)
    raise RuntimeError(f"Did not finish after {max_iters} chunks: {cmd_args}")


if __name__ == "__main__":
    run_until_done(sys.argv[1:])
