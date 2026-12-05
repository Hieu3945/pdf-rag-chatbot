"""Deploy the web app to a Hugging Face Space (free hosting for Gradio apps).

Only the files the app needs are uploaded (an allow-list), so your `.env` with the API key,
your PDFs, the local `chroma_db/` database and the tests never leave your computer.

The Space settings (Gradio SDK, Python version, title...) come from the YAML header at the
top of README.md, which is uploaded with the code.

Before the first deploy:
1. Create a Hugging Face account and a token with "Write" access
   (https://huggingface.co/settings/tokens).
2. Log in with `hf auth login`, or add `HF_TOKEN=<your token>` to `.env`.

Usage:
    python -m scripts.deploy_space --dry-run                     # list the files, upload nothing
    python -m scripts.deploy_space --space <user>/pdf-rag-chatbot --set-secrets
    python -m scripts.deploy_space --space <user>/pdf-rag-chatbot

`--set-secrets` copies GEMINI_API_KEY from `.env` into the Space secrets (and GEMINI_MODEL /
EMBED_MODEL, if set, into the Space variables). It is only needed once, or after the key
changes. The Space is created automatically if it does not exist yet.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent

# Everything the Space needs to run the app. Nothing else is uploaded.
TOP_LEVEL_FILES = ["README.md", "app.py", "requirements.txt"]
CODE_FOLDER = "src"

SECRET_NAMES = ["GEMINI_API_KEY"]  # hidden in the Space settings, never shown again
VARIABLE_NAMES = ["GEMINI_MODEL", "EMBED_MODEL"]  # optional, visible in the Space settings


def files_to_deploy(root: Path = ROOT) -> list[str]:
    """Return the paths (relative, with "/") of the files to upload, sorted.

    Raises FileNotFoundError if one of the required top-level files is missing.
    """
    missing = [name for name in TOP_LEVEL_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing file(s) needed by the Space: {', '.join(missing)}")
    code = [path.relative_to(root).as_posix() for path in (root / CODE_FOLDER).glob("*.py")]
    return sorted(TOP_LEVEL_FILES + code)


def stale_files(space_files: list[str], local_files: list[str]) -> list[str]:
    """Code files that are on the Space but no longer in the repo (e.g. a renamed module).

    Only files inside `src/` are removed, so files you added on the Space by hand stay.
    """
    return sorted(
        path
        for path in space_files
        if path.startswith(f"{CODE_FOLDER}/") and path not in local_files
    )


def copy_settings(api: HfApi, space: str) -> list[str]:
    """Copy the API key (as a secret) and the model names (as variables) to the Space.

    Returns the names that were copied. Raises SystemExit if GEMINI_API_KEY is not set.
    """
    copied = []
    for name in SECRET_NAMES:
        value = os.getenv(name)
        if not value:
            raise SystemExit(f"{name} is not set. Add it to .env, then run this again.")
        api.add_space_secret(space, name, value)
        copied.append(name)
    for name in VARIABLE_NAMES:
        value = os.getenv(name)
        if value:
            api.add_space_variable(space, name, value)
            copied.append(name)
    return copied


def deploy(
    space: str,
    api: HfApi,
    root: Path = ROOT,
    message: str = "Deploy app",
    set_secrets: bool = False,
) -> str:
    """Create the Space if needed, upload the app files in one commit and return its URL."""
    files = files_to_deploy(root)
    api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
    if set_secrets:
        print("Copied to the Space settings:", ", ".join(copy_settings(api, space)))

    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(root / path)) for path in files
    ]
    space_files = api.list_repo_files(space, repo_type="space")
    for path in stale_files(space_files, files):
        operations.append(CommitOperationDelete(path_in_repo=path))

    api.create_commit(space, operations, commit_message=message, repo_type="space")
    return f"https://huggingface.co/spaces/{space}"


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: python -m scripts.deploy_space --space <user>/<name>."""
    load_dotenv()  # reads HF_TOKEN, HF_SPACE and GEMINI_API_KEY from .env if they are there
    parser = argparse.ArgumentParser(description="Deploy the app to a Hugging Face Space.")
    parser.add_argument(
        "--space",
        default=os.getenv("HF_SPACE"),
        help="Space id like <hf-username>/pdf-rag-chatbot (default: HF_SPACE from .env)",
    )
    parser.add_argument(
        "--set-secrets",
        action="store_true",
        help="also copy GEMINI_API_KEY (and GEMINI_MODEL, EMBED_MODEL) to the Space settings",
    )
    parser.add_argument("--message", default="Deploy app", help="commit message on the Space")
    parser.add_argument(
        "--dry-run", action="store_true", help="only list the files that would be uploaded"
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print("Files that would be uploaded:")
        for path in files_to_deploy():
            print(f"  {path}")
        return 0

    if not args.space or args.space.count("/") != 1:
        parser.error("give the Space id as --space <hf-username>/<space-name> (or HF_SPACE)")
    if not get_token():
        print("Not logged in to Hugging Face: run `hf auth login`, or add HF_TOKEN to .env.")
        return 1

    url = deploy(args.space, HfApi(), message=args.message, set_secrets=args.set_secrets)
    print(f"Uploaded. The Space is building now (a few minutes the first time): {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
