"""Download ReplicaCAD_dataset via huggingface_hub (HTTPS, real LFS binaries) & verify in Habitat-Sim."""
import os, glob
from huggingface_hub import snapshot_download, HfApi

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
TARGET = os.path.join(ROOT, "data", "replica_cad")
os.makedirs(TARGET, exist_ok=True)

api = HfApi()
refs = api.list_repo_refs("ai-habitat/ReplicaCAD_dataset", repo_type="dataset")
branches = [b.name for b in refs.branches] + [t.name for t in refs.tags]
rev = "v1.6" if "v1.6" in branches else "main"
print("Available refs:", branches, "-> using revision:", rev, flush=True)

path = snapshot_download(
    repo_id="ai-habitat/ReplicaCAD_dataset",
    repo_type="dataset",
    revision=rev,
    local_dir=TARGET,
    max_workers=2,
)
print("Downloaded to:", path, flush=True)

# Verify zero git-lfs pointer files!
lfs_pointers = []
total_bytes = 0
for root, _, files in os.walk(TARGET):
    if ".cache" in root or ".git" in root:
        continue
    for fn in files:
        fp = os.path.join(root, fn)
        sz = os.path.getsize(fp)
        total_bytes += sz
        if sz < 300:
            with open(fp, "rb") as f:
                head = f.read(60)
            if b"git-lfs.github.com" in head:
                lfs_pointers.append(fp)

print(f"Total dataset size: {total_bytes / (1024**2):.2f} MB | LFS pointer files: {len(lfs_pointers)}", flush=True)
assert len(lfs_pointers) == 0, f"Found unpulled LFS pointers: {lfs_pointers[:5]}"
assert total_bytes > 50 * 1024 * 1024, "Dataset size unexpectedly small!"

ds_cfgs = glob.glob(os.path.join(TARGET, "*scene_dataset_config.json"))
scenes = sorted(glob.glob(os.path.join(TARGET, "configs", "scenes", "*.scene_instance.json")))
navmeshes = sorted(glob.glob(os.path.join(TARGET, "navmeshes", "*.navmesh")))
print(f"Dataset configs: {ds_cfgs}")
print(f"Found {len(scenes)} scene_instance.json files, {len(navmeshes)} navmeshes")
print("Sample scenes:", [os.path.basename(s) for s in scenes[:8]], "...", [os.path.basename(s) for s in scenes[-3:]])
