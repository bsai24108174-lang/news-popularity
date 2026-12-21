"""Deploy News Popularity across 3 Hugging Face repos (no Docker, free tier only).

1. Model repo:       HanzuRana/news-popularity-models  (model)
2. API Space:        HanzuRana/news-popularity-api     (Gradio SDK, ZeroGPU Free)
3. 3D Website Space: HanzuRana/news-popularity-3d      (Static SDK, HTML/CSS/Three.js)

Usage:
    set HF_TOKEN=hf_xxx
    python hf_deploy/deploy_all.py
"""
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

BASE = Path(__file__).parent
TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    print("ERROR: HF_TOKEN environment variable is not set.", file=sys.stderr)
    sys.exit(1)

api = HfApi(token=TOKEN)

REPOS = [
    {
        "repo_id": "HanzuRana/news-popularity-models",
        "repo_type": "model",
        "space_sdk": None,
        "folder": BASE / "model_repo",
        "url": "https://huggingface.co/HanzuRana/news-popularity-models",
    },
    {
        "repo_id": "HanzuRana/news-popularity-api",
        "repo_type": "space",
        "space_sdk": "gradio",
        "folder": BASE / "api_space",
        "url": "https://huggingface.co/spaces/HanzuRana/news-popularity-api",
    },
    {
        "repo_id": "HanzuRana/news-popularity-3d",
        "repo_type": "space",
        "space_sdk": "static",
        "folder": BASE / "web_3d_space",
        "url": "https://huggingface.co/spaces/HanzuRana/news-popularity-3d",
    },
]

for item in REPOS:
    print(f"\n==> Creating/updating {item['repo_id']} ({item['repo_type']}) ...")
    kwargs = {"repo_id": item["repo_id"], "repo_type": item["repo_type"], "exist_ok": True}
    if item["space_sdk"]:
        kwargs["space_sdk"] = item["space_sdk"]
    api.create_repo(**kwargs)

    print(f"    Uploading {item['folder']} ...")
    api.upload_folder(
        folder_path=str(item["folder"]),
        repo_id=item["repo_id"],
        repo_type=item["repo_type"],
        ignore_patterns=["__pycache__/*", ".DS_Store"],
    )
    print(f"    Done -> {item['url']}")

print("\nAll 3 repositories deployed successfully!")
print("Next: In https://huggingface.co/spaces/HanzuRana/news-popularity-api/settings, set Hardware to ZeroGPU (or leave on free CPU basic).")
