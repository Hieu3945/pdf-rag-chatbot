"""Tests for scripts/deploy_space.py and the Hugging Face Spaces header in README.md.

The Hugging Face API is replaced by a fake that records the calls, so no token or network
is needed and nothing is uploaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, metadata_load

from scripts import deploy_space

ROOT = Path(__file__).resolve().parent.parent


class FakeHfApi:
    """Records what the deploy script asks Hugging Face to do."""

    def __init__(self, space_files: list[str] | None = None) -> None:
        self.space_files = space_files or [".gitattributes", "README.md"]
        self.created: list[tuple[str, dict[str, Any]]] = []
        self.secrets: dict[str, str] = {}
        self.variables: dict[str, str] = {}
        self.commits: list[dict[str, Any]] = []

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        self.created.append((repo_id, kwargs))

    def add_space_secret(self, repo_id: str, key: str, value: str) -> None:
        self.secrets[key] = value

    def add_space_variable(self, repo_id: str, key: str, value: str) -> None:
        self.variables[key] = value

    def list_repo_files(self, repo_id: str, **kwargs: Any) -> list[str]:
        return self.space_files

    def create_commit(self, repo_id: str, operations: list[Any], **kwargs: Any) -> None:
        self.commits.append({"repo_id": repo_id, "operations": list(operations), **kwargs})


def make_project(root: Path) -> Path:
    """A tiny project with the files the Space needs, plus files that must stay local."""
    for name in ["README.md", "app.py", "requirements.txt", "src/llm.py", "src/rag.py"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    (root / ".env").write_text("GEMINI_API_KEY=secret")
    (root / "chroma_db").mkdir()
    (root / "chroma_db" / "chroma.sqlite3").write_text("db")
    (root / "tests").mkdir()
    (root / "tests" / "test_app.py").write_text("x")
    return root


def test_files_to_deploy_uses_the_allow_list(tmp_path: Path) -> None:
    root = make_project(tmp_path)

    assert deploy_space.files_to_deploy(root) == [
        "README.md",
        "app.py",
        "requirements.txt",
        "src/llm.py",
        "src/rag.py",
    ]


def test_files_to_deploy_in_this_repo_never_includes_secrets_or_data() -> None:
    files = deploy_space.files_to_deploy(ROOT)

    assert {"README.md", "app.py", "requirements.txt", "src/rag.py"} <= set(files)
    assert not any(f.startswith((".env", "chroma_db", "data/", "tests/")) for f in files)


def test_files_to_deploy_reports_a_missing_file(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    (root / "app.py").unlink()

    with pytest.raises(FileNotFoundError, match="app.py"):
        deploy_space.files_to_deploy(root)


def test_stale_files_only_removes_old_code() -> None:
    space = [".gitattributes", "README.md", "src/old.py", "src/rag.py", "example.pdf"]

    assert deploy_space.stale_files(space, ["README.md", "src/rag.py"]) == ["src/old.py"]


def test_deploy_uploads_the_app_in_one_commit(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    api = FakeHfApi(space_files=[".gitattributes", "README.md", "src/old.py"])

    url = deploy_space.deploy("me/pdf-chat", api, root=root, message="Deploy abc123")

    assert url == "https://huggingface.co/spaces/me/pdf-chat"
    assert api.created == [
        ("me/pdf-chat", {"repo_type": "space", "space_sdk": "gradio", "exist_ok": True})
    ]
    (commit,) = api.commits
    assert commit["commit_message"] == "Deploy abc123"
    assert commit["repo_type"] == "space"
    added = [op.path_in_repo for op in commit["operations"] if isinstance(op, CommitOperationAdd)]
    deleted = [
        op.path_in_repo for op in commit["operations"] if isinstance(op, CommitOperationDelete)
    ]
    assert added == deploy_space.files_to_deploy(root)
    assert deleted == ["src/old.py"]
    assert api.secrets == {}  # secrets are only copied when asked


def test_deploy_can_copy_the_api_key_and_model_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    api = FakeHfApi()

    deploy_space.deploy("me/pdf-chat", api, root=make_project(tmp_path), set_secrets=True)

    assert api.secrets == {"GEMINI_API_KEY": "test-key"}
    assert api.variables == {"GEMINI_MODEL": "gemini-test"}


def test_set_secrets_without_api_key_stops_before_uploading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    api = FakeHfApi()

    with pytest.raises(SystemExit, match="GEMINI_API_KEY is not set"):
        deploy_space.deploy("me/pdf-chat", api, root=make_project(tmp_path), set_secrets=True)
    assert api.commits == []


def test_main_dry_run_lists_files_without_a_token(capsys: pytest.CaptureFixture[str]) -> None:
    assert deploy_space.main(["--dry-run"]) == 0

    output = capsys.readouterr().out
    assert "app.py" in output
    assert ".env" not in output


def test_main_rejects_a_bad_space_id() -> None:
    with pytest.raises(SystemExit):
        deploy_space.main(["--space", "no-username"])


def test_main_asks_to_log_in_without_a_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(deploy_space, "get_token", lambda: None)

    assert deploy_space.main(["--space", "me/pdf-chat"]) == 1
    assert "hf auth login" in capsys.readouterr().out


def test_readme_has_a_valid_spaces_header() -> None:
    """Hugging Face reads the Space settings from the YAML block at the top of README.md."""
    meta = metadata_load(ROOT / "README.md")

    assert meta is not None
    assert meta["sdk"] == "gradio"
    assert (ROOT / meta["app_file"]).is_file()
    assert int(str(meta["sdk_version"]).split(".")[0]) >= 6  # requirements.txt: gradio>=6.0
    assert str(meta["python_version"]) == "3.10"
    assert len(meta["short_description"]) <= 60  # longer descriptions are rejected
