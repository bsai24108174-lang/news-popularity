"""Upload the app to a Hugging Face Space (Gradio SDK, no Dockerfile).

    pip install huggingface_hub
    export HF_TOKEN=hf_xxx            # a *write* token from huggingface.co/settings/tokens
    python deploy_to_hf.py YOUR-USERNAME/news-popularity

Afterwards open the Space -> Settings -> Hardware -> choose "ZeroGPU".
"""
import os, sys
from huggingface_hub import HfApi
repo = sys.argv[1]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=".", repo_id=repo, repo_type="space",
                  ignore_patterns=["data/*", "training/*", "web_src/*", ".git/*", "__pycache__/*", "docs/screenshots/*", "deploy_to_hf.py"])
print("Uploaded ->", f"https://huggingface.co/spaces/{repo}")
