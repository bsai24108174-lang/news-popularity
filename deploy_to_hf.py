"""Update Hugging Face. Log in first with:  hf auth login   (never put a token in a file)

    python deploy_to_hf.py                 # website only
    python deploy_to_hf.py --replace-old   # also REPLACES the old API Space and model repo files
"""
import sys
from huggingface_hub import HfApi

api = HfApi()
SITE = "HanzuRana/news-popularity-3d"
OLD_API = "HanzuRana/News_popularity"
MODELS = "HanzuRana/news-popularity-models"
URL = f"https://huggingface.co/spaces/{SITE}"

api.create_repo(SITE, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path="web", repo_id=SITE, repo_type="space")
print("Website:", URL)

if "--replace-old" in sys.argv:
    # The old Space becomes a simple page pointing to the new website (no GPU, no quota)
    card = "---\ntitle: News Popularity\nsdk: static\napp_file: index.html\n---\n"
    page = f'<p>This project moved to <a href="{URL}" target="_top">the 3D website</a>.</p>'
    api.upload_file(path_or_fileobj=page.encode(), path_in_repo="index.html", repo_id=OLD_API, repo_type="space")
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=OLD_API, repo_type="space")
    api.delete_files(repo_id=OLD_API, repo_type="space", delete_patterns=["app.py", "requirements.txt"])

    old = [f for f in api.list_repo_files(MODELS) if f not in (".gitattributes", "README.md", "model.json")]
    api.upload_file(path_or_fileobj="web/model.json", path_in_repo="model.json", repo_id=MODELS)
    api.upload_file(path_or_fileobj="README.md", path_in_repo="README.md", repo_id=MODELS)
    api.upload_file(path_or_fileobj="docs/results.csv", path_in_repo="results.csv", repo_id=MODELS)
    stale = [f for f in old if f != "results.csv"]
    if stale:
        api.delete_files(repo_id=MODELS, delete_patterns=stale)
    print("Old Space and model repo replaced.")
