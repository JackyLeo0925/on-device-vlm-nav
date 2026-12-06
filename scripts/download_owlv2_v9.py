"""Download google/owlv2-base-patch16-ensemble via snapshot_download (direct HF -> hf-mirror fallback)."""
import os
from huggingface_hub import snapshot_download

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OUT_DIR = os.path.join(ROOT, "models", "owlv2-base-patch16-ensemble")
os.makedirs(OUT_DIR, exist_ok=True)

for ep in ("https://huggingface.co", "https://hf-mirror.com"):
    try:
        print(f"Trying snapshot_download from {ep} ...", flush=True)
        os.environ["HF_ENDPOINT"] = ep
        snapshot_download(
            repo_id="google/owlv2-base-patch16-ensemble",
            local_dir=OUT_DIR,
            endpoint=ep,
            ignore_patterns=["*.msgpack", "*.h5", "flax_*", "tf_*"],
        )
        assert os.path.exists(os.path.join(OUT_DIR, "preprocessor_config.json")), "Missing preprocessor_config.json"
        print("OWLV2_DOWNLOAD_OK:", OUT_DIR, flush=True)
        break
    except Exception as e:
        print(f"Failed from {ep}: {e}", flush=True)
else:
    raise RuntimeError("Could not download google/owlv2-base-patch16-ensemble from either HF or hf-mirror")
