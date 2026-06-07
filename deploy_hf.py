r"""Deploy this repo to a Hugging Face Space (Docker SDK).

Usage (PowerShell):
    $env:HF_TOKEN="hf_xxx"          # a WRITE token from huggingface.co/settings/tokens
    $env:HF_USER="your-username"
    $env:HF_SPACE="mammogram-screening-aid"   # optional, this is the default
    & .\.venv\Scripts\python.exe deploy_hf.py

Requires: pip install huggingface_hub  (deploy-time only; not a runtime dependency).
Creates the Space if needed, uploads the repo (model weights go via LFS automatically),
and Hugging Face then builds the Dockerfile and serves the app.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Load credentials from a local .env if present (python-dotenv ships with uvicorn).
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

# Hugging Face Spaces requires YAML front-matter in README.md (sdk, app_port, ...).
# The GitHub README omits it so it renders cleanly, so we inject it for the Space.
HF_FRONTMATTER = """---
title: Mammogram Screening Aid
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
---
"""

# Files/dirs not needed in the Space (kept lean; Docker rebuilds the frontend).
IGNORE = [
    ".venv/*", ".tools/*", "data/*", "**/node_modules/*", "frontend/dist/*",
    "**/__pycache__/*", "*.pyc", ".git/*",
    "artifacts/model.pt", "artifacts/metrics.json", "artifacts/*.png",
]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    user = os.environ.get("HF_USER") or (sys.argv[1] if len(sys.argv) > 1 else None)
    space = os.environ.get("HF_SPACE", "mammogram-screening-aid")
    if not token or not user:
        print("Missing credentials.\n"
              "Set HF_TOKEN (write token) and HF_USER, e.g.:\n"
              '  $env:HF_TOKEN="hf_xxx"; $env:HF_USER="you"; py deploy_hf.py')
        sys.exit(1)

    from huggingface_hub import HfApi

    repo_id = f"{user}/{space}"
    api = HfApi(token=token)
    print(f"Creating/Updating Space: {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE,
        commit_message="Deploy mammogram classifier (Docker Space)",
    )
    # The model lives under artifacts/ and matches .gitignore's "/artifacts/*.pt",
    # which upload_folder honors — so upload it explicitly (LFS) to guarantee it's
    # in the Docker build context.
    api.upload_file(
        path_or_fileobj=str(ROOT / "artifacts" / "model_mil.pt"),
        path_in_repo="artifacts/model_mil.pt",
        repo_id=repo_id,
        repo_type="space",
        commit_message="Add attention-MIL model weights (LFS)",
    )
    # Upload a README WITH the HF front-matter (the repo's README omits it for GitHub).
    hf_readme = HF_FRONTMATTER + "\n" + (ROOT / "README.md").read_text(encoding="utf-8")
    api.upload_file(
        path_or_fileobj=hf_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="space",
        commit_message="Space README with required front-matter",
    )
    print(f"\nPushed. Space page:  https://huggingface.co/spaces/{repo_id}")
    print(f"Live app (after the build finishes):  https://{user}-{space}.hf.space")


if __name__ == "__main__":
    main()
