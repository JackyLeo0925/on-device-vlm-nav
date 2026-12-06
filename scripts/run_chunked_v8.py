"""Resilient chunked runner for v8 using process-group SIGKILL and file-backed logs (immune to pipe deadlock)."""
import os
import signal
import subprocess
import sys
import tempfile
import time

PY = sys.executable


def run_until_done(cmd_args, chunk_timeout=360, max_iters=80):
    for it in range(1, max_iters + 1):
        print(f"=== [Chunk {it}] {' '.join(cmd_args)} ===", flush=True)
        fd, log_path = tempfile.mkstemp(prefix="v8_chunk_", suffix=".log")
        os.close(fd)
        try:
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(
                    [PY] + cmd_args,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=chunk_timeout)
                except subprocess.TimeoutExpired:
                    print(f"[Chunk {it}] Timeout ({chunk_timeout}s) hit — SIGKILLing process group and resuming from checkpoint!", flush=True)
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    rc = -9
            with open(log_path, "r", errors="replace") as lf:
                out = lf.read()
            lines = out.splitlines()
            for line in lines[-25:]:
                print(line, flush=True)
            if rc not in (0, -9):
                print(f"[Chunk {it}] Non-zero exit ({rc})", flush=True)
            if "REMAINING_EPS=0" in out:
                print(f"=== [Completed!] {' '.join(cmd_args)} ===", flush=True)
                return
            time.sleep(2)
        finally:
            try:
                os.remove(log_path)
            except OSError:
                pass
    raise RuntimeError(f"Did not finish after {max_iters} chunks: {cmd_args}")


if __name__ == "__main__":
    run_until_done(sys.argv[1:])
