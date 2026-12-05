"""Tests for Colab/Kaggle artifact sync pipeline, CLI, and runner notebook."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import mlflow
import pytest
from typer.testing import CliRunner

from memo2.cli import app
from memo2.sync import (
    HFHubStore,
    LocalDirectoryStore,
    parse_sqlite_uri,
    pull_artifacts,
    push_artifacts,
    resolve_stores,
    restore_sqlite_db,
    run_sync_smoke_test,
    snapshot_sqlite_db,
)

runner = CliRunner()
NOTEBOOK_PATH = (
    Path(__file__).resolve().parent.parent
    / "notebooks"
    / "01_colab_kaggle_runner.ipynb"
)


class FakeHFHubApi:
    """In-filesystem fake of ``huggingface_hub.HfApi`` for offline round-trip tests."""

    def __init__(self, remote_root: Path) -> None:
        self.remote_root = remote_root
        self.created_repos: list[tuple[str, str, bool]] = []

    def create_repo(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        private: bool = True,
        exist_ok: bool = True,
    ) -> object:
        self.created_repos.append((repo_id, repo_type, private))
        (self.remote_root / repo_id).mkdir(parents=True, exist_ok=True)
        return {"repo_id": repo_id, "exist_ok": exist_ok}

    def upload_folder(
        self,
        *,
        folder_path: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
    ) -> object:
        src_root = Path(folder_path)
        dst_root = self.remote_root / repo_id / path_in_repo
        for src in src_root.rglob("*"):
            if src.is_file():
                dst = dst_root / src.relative_to(src_root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return {"path_in_repo": path_in_repo, "repo_type": repo_type}

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
    ) -> object:
        dst = self.remote_root / repo_id / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(path_or_fileobj), dst)
        return {"path_in_repo": path_in_repo, "repo_type": repo_type}

    def snapshot_download(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        allow_patterns: list[str] | str | None = None,
        local_dir: str | None = None,
    ) -> str:
        assert local_dir is not None
        repo_dir = self.remote_root / repo_id
        dst_root = Path(local_dir)
        patterns = (
            [allow_patterns]
            if isinstance(allow_patterns, str)
            else list(allow_patterns or ["**"])
        )
        prefixes = [p.split("*")[0].rstrip("/") for p in patterns]
        for src in repo_dir.rglob("*"):
            if src.is_file():
                rel = src.relative_to(repo_dir).as_posix()
                if any(rel.startswith(f"{pref}/") or rel == pref for pref in prefixes):
                    dst = dst_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        return local_dir

    def hf_hub_download(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str = "model",
        local_dir: str | None = None,
    ) -> str:
        assert local_dir is not None
        src = self.remote_root / repo_id / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing fake HF file: {src}")
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)


def test_parse_sqlite_uri_variants() -> None:
    """parse_sqlite_uri handles relative, absolute, and non-SQLite URIs."""
    assert parse_sqlite_uri("sqlite:///mlflow.db") == Path("mlflow.db")
    assert parse_sqlite_uri("sqlite:////tmp/mlflow.db") == Path("/tmp/mlflow.db")
    assert parse_sqlite_uri("sqlite:///:memory:") is None
    assert parse_sqlite_uri("http://127.0.0.1:5000") is None


def test_sqlite_snapshot_and_atomic_restore_clears_wal(tmp_path: Path) -> None:
    """snapshot_sqlite_db and restore_sqlite_db preserve WAL transactions safely."""
    src_db = tmp_path / "src.db"
    with sqlite3.connect(src_db) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT);")
        conn.execute("INSERT INTO items (val) VALUES ('ok');")
        conn.commit()

    snap = snapshot_sqlite_db(src_db, tmp_path / "snap.db")
    dst_db = tmp_path / "dst.db"
    stale_wal = tmp_path / "dst.db-wal"
    stale_wal.write_text("stale-wal", encoding="utf-8")

    restore_sqlite_db(snap, dst_db)
    assert not stale_wal.exists()
    with sqlite3.connect(dst_db) as check_conn:
        rows = check_conn.execute("SELECT val FROM items;").fetchall()
    assert rows == [("ok",)]


def test_local_store_rejects_unsafe_paths_and_missing_files(tmp_path: Path) -> None:
    """LocalDirectoryStore rejects traversal paths and missing remote artifacts."""
    store = LocalDirectoryStore(tmp_path / "drive")
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsafe remote artifact path"):
        store.upload_file(sample, "../escape.txt")
    with pytest.raises(ValueError, match="Unsafe remote artifact path"):
        store.download_dir("/abs/path", tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        store.download_file("missing.bin", tmp_path / "out.bin")


def test_hf_store_validation_and_round_trip(tmp_path: Path) -> None:
    """HFHubStore validates credentials and round-trips folders/files via fake API."""
    with pytest.raises(ValueError, match="HF_TOKEN"):
        HFHubStore(repo_id="user/memo2-artifacts", token=None)
    with pytest.raises(ValueError, match="MEMO2_HF_REPO"):
        HFHubStore(repo_id="   ", token="tok")

    fake_api = FakeHFHubApi(tmp_path / "hf_remote")
    store = HFHubStore(repo_id="user/memo2-artifacts", token="hf_test", api=fake_api)

    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "nested").mkdir(parents=True)
    (ckpt_dir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (ckpt_dir / "nested" / "weights.bin").write_bytes(b"\x00\x01\x02")

    uploaded = store.upload_dir(ckpt_dir, "runs/r1/checkpoint")
    assert uploaded == ["adapter_config.json", "nested/weights.bin"]
    assert fake_api.created_repos == [("user/memo2-artifacts", "model", True)]

    restored_dir = tmp_path / "restored"
    downloaded = store.download_dir("runs/r1/checkpoint", restored_dir)
    assert downloaded == ["adapter_config.json", "nested/weights.bin"]
    assert (restored_dir / "nested" / "weights.bin").read_bytes() == b"\x00\x01\x02"


def test_resolve_stores_and_smoke_test_both_backends(tmp_path: Path) -> None:
    """run_sync_smoke_test verifies dummy checkpoint + MLflow DB across both backends."""
    with pytest.raises(ValueError, match="No sync backend configured"):
        resolve_stores(backend="auto")

    fake_api = FakeHFHubApi(tmp_path / "hf_remote")
    drive_root = tmp_path / "gdrive"
    stores = resolve_stores(
        backend="both",
        hf_token="hf_test",
        hf_repo="user/memo2-artifacts",
        drive_dir=drive_root,
        hf_api=fake_api,
    )
    assert [s.name for s in stores] == ["hf", "drive"]

    report = run_sync_smoke_test(stores=stores, remote_prefix="smoke_tests/unit")
    assert report.passed is True
    assert len(report.results) == 2
    for res in report.results:
        assert res.checkpoint_verified is True
        assert res.mlflow_run_verified is True
        assert res.verified_files == ["adapter_config.json", "dummy_adapter.bin"]


def test_push_and_pull_artifacts_round_trip(tmp_path: Path) -> None:
    """push_artifacts and pull_artifacts restore checkpoint and MLflow SQLite run."""
    drive_root = tmp_path / "drive"
    store = LocalDirectoryStore(drive_root)

    ckpt_src = tmp_path / "ckpt_src"
    ckpt_src.mkdir()
    (ckpt_src / "adapter_model.safetensors").write_bytes(b"weights-v1")

    db_src = tmp_path / "src_mlflow.db"
    uri_src = f"sqlite:///{db_src}"
    client = mlflow.tracking.MlflowClient(tracking_uri=uri_src)
    exp_id = client.create_experiment(
        "sync-roundtrip",
        artifact_location=(tmp_path / "mlartifacts").as_uri(),
    )
    run = client.create_run(experiment_id=exp_id, run_name="trial-1")
    client.log_param(run.info.run_id, "lr", "2e-4")
    client.log_metric(run.info.run_id, "loss", 0.42)
    client.set_terminated(run.info.run_id)

    pushed = push_artifacts(
        stores=[store],
        remote_prefix="phase0/demo",
        checkpoint_dir=ckpt_src,
        mlflow_tracking_uri=uri_src,
        include_mlruns=False,
    )
    assert len(pushed) == 1
    assert pushed[0].mlflow_db_synced is True

    ckpt_dst = tmp_path / "ckpt_dst"
    db_dst = tmp_path / "restored" / "mlflow.db"
    pulled = pull_artifacts(
        store=store,
        remote_prefix="phase0/demo",
        checkpoint_dir=ckpt_dst,
        mlflow_tracking_uri=f"sqlite:///{db_dst}",
        mlflow_db_filename="src_mlflow.db",
    )
    assert pulled.checkpoint_files == ["adapter_model.safetensors"]
    assert (ckpt_dst / "adapter_model.safetensors").read_bytes() == b"weights-v1"
    restored_client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{db_dst}")
    restored_run = restored_client.get_run(run.info.run_id)
    assert restored_run.data.params["lr"] == "2e-4"
    assert restored_run.data.metrics["loss"] == pytest.approx(0.42)


def test_cli_sync_smoke_test_and_push_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """memo2 sync-smoke-test, sync-push, and sync-pull execute cleanly via CLI."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("MEMO2_HF_REPO", raising=False)
    monkeypatch.delenv("MEMO2_DRIVE_DIR", raising=False)

    drive_dir = tmp_path / "drive_mount"
    smoke_res = runner.invoke(
        app,
        [
            "sync-smoke-test",
            "--backend",
            "drive",
            "--drive-dir",
            str(drive_dir),
            "--prefix",
            "smoke_tests/cli",
        ],
    )
    assert smoke_res.exit_code == 0, smoke_res.stdout
    assert "Sync smoke test PASSED." in smoke_res.stdout

    ckpt_in = tmp_path / "ckpt_in"
    ckpt_in.mkdir()
    (ckpt_in / "config.json").write_text('{"ok": true}', encoding="utf-8")

    push_res = runner.invoke(
        app,
        [
            "sync-push",
            "--backend",
            "drive",
            "--drive-dir",
            str(drive_dir),
            "--prefix",
            "cli_run",
            "--checkpoint-dir",
            str(ckpt_in),
            "--no-mlruns",
        ],
    )
    assert push_res.exit_code == 0, push_res.stdout
    assert "Pushed" in push_res.stdout

    ckpt_out = tmp_path / "ckpt_out"
    pull_res = runner.invoke(
        app,
        [
            "sync-pull",
            "--backend",
            "drive",
            "--drive-dir",
            str(drive_dir),
            "--prefix",
            "cli_run",
            "--checkpoint-dir",
            str(ckpt_out),
            "--mlflow-uri",
            "http://disabled",
        ],
    )
    assert pull_res.exit_code == 0, pull_res.stdout
    assert (ckpt_out / "config.json").read_text(encoding="utf-8") == '{"ok": true}'

    missing_res = runner.invoke(app, ["sync-smoke-test", "--backend", "auto"])
    assert missing_res.exit_code == 1


def test_colab_kaggle_runner_notebook_hygiene() -> None:
    """Runner notebook has valid syntax, secret-first ordering, and no hardcoded paths."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    ]
    assert len(code_cells) >= 4

    joined = "\n".join(code_cells)
    assert "<user>" not in joined
    assert "AIza" not in joined
    assert "hf_" not in joined
    assert "sync-smoke-test" in joined
    assert "uv" in joined and "--extra" in joined and "gpu" in joined

    for idx, src in enumerate(code_cells):
        compile(src, f"{NOTEBOOK_PATH.name}#cell_{idx}", "exec")

    secret_idx = next(
        i for i, src in enumerate(code_cells) if "UserSecretsClient" in src
    )
    repo_idx = next(
        i
        for i, src in enumerate(code_cells)
        if "MEMO2_REPO_URL" in src and "git" in src
    )
    assert secret_idx < repo_idx
