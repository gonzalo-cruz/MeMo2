"""Artifact persistence and round-trip verification for HF Hub and Google Drive."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import uuid
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol, cast

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SyncBackend = Literal["auto", "hf", "drive", "both"]


class ArtifactStore(Protocol):
    """Protocol for uploading and downloading checkpoint and tracking artifacts."""

    @property
    def name(self) -> str:
        """Short backend identifier."""
        ...

    def upload_dir(self, local_dir: Path, remote_subdir: str) -> list[str]:
        """Upload all files in ``local_dir`` under ``remote_subdir``."""
        ...

    def download_dir(self, remote_subdir: str, local_dir: Path) -> list[str]:
        """Download all files from ``remote_subdir`` into ``local_dir``."""
        ...

    def upload_file(self, local_file: Path, remote_path: str) -> str:
        """Upload a single file to ``remote_path``."""
        ...

    def download_file(self, remote_path: str, local_file: Path) -> Path:
        """Download ``remote_path`` to ``local_file``."""
        ...


class HFHubApiProtocol(Protocol):
    """Minimal subset of ``huggingface_hub.HfApi`` needed for artifact sync."""

    def create_repo(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        private: bool = True,
        exist_ok: bool = True,
    ) -> object:
        """Ensure target repository exists."""
        ...

    def upload_folder(
        self,
        *,
        folder_path: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
    ) -> object:
        """Upload a local directory tree into the repository."""
        ...

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
    ) -> object:
        """Upload a single file into the repository."""
        ...

    def snapshot_download(
        self,
        *,
        repo_id: str,
        repo_type: str = "model",
        allow_patterns: list[str] | str | None = None,
        local_dir: str | None = None,
    ) -> str:
        """Download matching repository files to ``local_dir``."""
        ...

    def hf_hub_download(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str = "model",
        local_dir: str | None = None,
    ) -> str:
        """Download a single repository file to ``local_dir``."""
        ...


class SyncResult(BaseModel):
    """Summary of files transferred during a push or pull operation."""

    backend: str
    remote_prefix: str
    checkpoint_files: list[str] = Field(default_factory=list)
    mlflow_db_synced: bool = False
    mlruns_files: list[str] = Field(default_factory=list)


class StoreSmokeResult(BaseModel):
    """Round-trip verification outcome for a single artifact store backend."""

    backend: str
    remote_prefix: str
    checkpoint_verified: bool
    mlflow_run_verified: bool
    verified_files: list[str]
    run_id: str


class SmokeTestReport(BaseModel):
    """Aggregate report across all verified artifact backends."""

    passed: bool
    results: list[StoreSmokeResult]


def _validate_rel_path(rel_path: str) -> PurePosixPath:
    """Normalize a relative POSIX path and reject traversal or absolute paths."""
    cleaned = rel_path.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Remote artifact path cannot be empty.")
    posix = PurePosixPath(cleaned)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe remote artifact path: {rel_path!r}")
    return posix


def parse_sqlite_uri(tracking_uri: str) -> Path | None:
    """Extract the filesystem path from a ``sqlite:///...`` MLflow tracking URI.

    Args:
        tracking_uri: MLflow tracking URI string.

    Returns:
        Resolved ``Path`` for SQLite URIs, or ``None`` for non-SQLite URIs.
    """
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    raw_path = tracking_uri[len(prefix) :]
    if not raw_path or raw_path == ":memory:":
        return None
    return Path(raw_path)


def snapshot_sqlite_db(src_db: Path, dst_db: Path) -> Path:
    """Create a consistent backup copy of a SQLite database using ``Connection.backup``.

    Args:
        src_db: Existing source SQLite database file.
        dst_db: Destination file path for the snapshot.

    Returns:
        Path to the created snapshot file.

    Raises:
        FileNotFoundError: If ``src_db`` does not exist.
    """
    if not src_db.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {src_db}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    if dst_db.exists():
        dst_db.unlink()
    with (
        contextlib.closing(sqlite3.connect(src_db)) as src_conn,
        contextlib.closing(sqlite3.connect(dst_db)) as dst_conn,
    ):
        src_conn.backup(dst_conn)
    return dst_db


def restore_sqlite_db(src_db: Path, dst_db: Path) -> Path:
    """Atomically restore a SQLite database and clear stale WAL/SHM sidecar files.

    Args:
        src_db: Downloaded SQLite snapshot file.
        dst_db: Target local SQLite database path.

    Returns:
        Path to the restored database file.

    Raises:
        FileNotFoundError: If ``src_db`` does not exist.
    """
    if not src_db.exists():
        raise FileNotFoundError(f"SQLite snapshot not found: {src_db}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_db.with_name(f".{dst_db.name}.{uuid.uuid4().hex}.tmp")
    try:
        snapshot_sqlite_db(src_db, tmp_path)
        os.replace(tmp_path, dst_db)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{dst_db}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dst_db


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalDirectoryStore:
    """Filesystem-backed artifact store (Google Drive mount or local directory)."""

    def __init__(self, root: Path, backend_name: str = "drive") -> None:
        """Initialize the store rooted at ``root``.

        Args:
            root: Base directory for artifact storage (created on upload).
            backend_name: Logical backend label reported in sync results.
        """
        self.root = root
        self._name = backend_name

    @property
    def name(self) -> str:
        """Short backend identifier."""
        return self._name

    def upload_dir(self, local_dir: Path, remote_subdir: str) -> list[str]:
        """Copy all files in ``local_dir`` into ``self.root / remote_subdir``."""
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        rel = _validate_rel_path(remote_subdir)
        dest_root = self.root / rel
        uploaded: list[str] = []
        for src in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            rel_file = src.relative_to(local_dir)
            dst = dest_root / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            uploaded.append(rel_file.as_posix())
        return uploaded

    def download_dir(self, remote_subdir: str, local_dir: Path) -> list[str]:
        """Copy all files from ``self.root / remote_subdir`` into ``local_dir``."""
        rel = _validate_rel_path(remote_subdir)
        src_root = self.root / rel
        if not src_root.is_dir():
            raise FileNotFoundError(f"Remote directory not found: {src_root}")
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[str] = []
        for src in sorted(p for p in src_root.rglob("*") if p.is_file()):
            rel_file = src.relative_to(src_root)
            dst = local_dir / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            downloaded.append(rel_file.as_posix())
        return downloaded

    def upload_file(self, local_file: Path, remote_path: str) -> str:
        """Copy ``local_file`` into ``self.root / remote_path``."""
        if not local_file.is_file():
            raise FileNotFoundError(f"Local file not found: {local_file}")
        rel = _validate_rel_path(remote_path)
        dst = self.root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_file, dst)
        return rel.as_posix()

    def download_file(self, remote_path: str, local_file: Path) -> Path:
        """Copy ``self.root / remote_path`` to ``local_file``."""
        rel = _validate_rel_path(remote_path)
        src = self.root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Remote file not found: {src}")
        local_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_file)
        return local_file


def _make_hf_api(token: str) -> HFHubApiProtocol:
    """Construct a ``huggingface_hub.HfApi`` client lazily."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace Hub sync requires `huggingface-hub`. "
            "Install GPU dependencies with `uv sync --extra gpu`."
        ) from exc
    return cast(HFHubApiProtocol, HfApi(token=token))


class HFHubStore:
    """HuggingFace Hub artifact store for checkpoints and MLflow snapshots."""

    def __init__(
        self,
        repo_id: str,
        token: str | None = None,
        repo_type: str = "model",
        private: bool = True,
        api: HFHubApiProtocol | None = None,
    ) -> None:
        """Initialize the HuggingFace Hub artifact store.

        Args:
            repo_id: Target repository ID (``owner/repo``).
            token: HuggingFace access token (required unless ``api`` is injected).
            repo_type: HuggingFace repository type (``model`` or ``dataset``).
            private: Whether to create the repository as private if absent.
            api: Optional injectable client matching ``HFHubApiProtocol`` for tests.
        """
        if not repo_id.strip():
            raise ValueError("MEMO2_HF_REPO is required for HuggingFace Hub sync.")
        if api is None and (not token or not token.strip()):
            raise ValueError("HF_TOKEN is required for HuggingFace Hub sync.")
        self.repo_id = repo_id.strip()
        self.repo_type = repo_type
        self.private = private
        self._token = token
        self._api = api
        self._repo_ensured = False

    @property
    def name(self) -> str:
        """Short backend identifier."""
        return "hf"

    def _client(self) -> HFHubApiProtocol:
        if self._api is None:
            assert self._token is not None
            self._api = _make_hf_api(self._token)
        return self._api

    def _ensure_repo(self) -> None:
        if not self._repo_ensured:
            self._client().create_repo(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                private=self.private,
                exist_ok=True,
            )
            self._repo_ensured = True

    def upload_dir(self, local_dir: Path, remote_subdir: str) -> list[str]:
        """Upload all files in ``local_dir`` to ``remote_subdir`` in the HF repo."""
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        rel = _validate_rel_path(remote_subdir)
        files = sorted(
            p.relative_to(local_dir).as_posix()
            for p in local_dir.rglob("*")
            if p.is_file()
        )
        if not files:
            raise ValueError(f"Refusing to upload empty directory: {local_dir}")
        self._ensure_repo()
        self._client().upload_folder(
            folder_path=str(local_dir),
            path_in_repo=rel.as_posix(),
            repo_id=self.repo_id,
            repo_type=self.repo_type,
        )
        return files

    def download_dir(self, remote_subdir: str, local_dir: Path) -> list[str]:
        """Download files under ``remote_subdir`` from the HF repo to ``local_dir``."""
        rel = _validate_rel_path(remote_subdir)
        local_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="memo2_hf_dir_") as tmp:
            staging = Path(tmp)
            self._client().snapshot_download(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                allow_patterns=[f"{rel.as_posix()}/**", f"{rel.as_posix()}/*"],
                local_dir=str(staging),
            )
            src_root = staging / rel
            if not src_root.is_dir():
                raise FileNotFoundError(
                    f"Remote directory {rel.as_posix()!r} not found in {self.repo_id!r}"
                )
            downloaded: list[str] = []
            for src in sorted(p for p in src_root.rglob("*") if p.is_file()):
                rel_file = src.relative_to(src_root)
                dst = local_dir / rel_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                downloaded.append(rel_file.as_posix())
        if not downloaded:
            raise FileNotFoundError(
                f"No files downloaded from {rel.as_posix()!r} in {self.repo_id!r}"
            )
        return downloaded

    def upload_file(self, local_file: Path, remote_path: str) -> str:
        """Upload a single file to ``remote_path`` in the HF repo."""
        if not local_file.is_file():
            raise FileNotFoundError(f"Local file not found: {local_file}")
        rel = _validate_rel_path(remote_path)
        self._ensure_repo()
        self._client().upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=rel.as_posix(),
            repo_id=self.repo_id,
            repo_type=self.repo_type,
        )
        return rel.as_posix()

    def download_file(self, remote_path: str, local_file: Path) -> Path:
        """Download a single file at ``remote_path`` from the HF repo."""
        rel = _validate_rel_path(remote_path)
        local_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="memo2_hf_file_") as tmp:
            downloaded = Path(
                self._client().hf_hub_download(
                    repo_id=self.repo_id,
                    filename=rel.as_posix(),
                    repo_type=self.repo_type,
                    local_dir=tmp,
                )
            )
            if not downloaded.is_file():
                downloaded = Path(tmp) / rel
            if not downloaded.is_file():
                raise FileNotFoundError(
                    f"Remote file {rel.as_posix()!r} not found in {self.repo_id!r}"
                )
            shutil.copy2(downloaded, local_file)
        return local_file


def resolve_stores(
    backend: SyncBackend = "auto",
    hf_token: str | None = None,
    hf_repo: str | None = None,
    drive_dir: Path | None = None,
    hf_repo_type: str = "model",
    hf_api: HFHubApiProtocol | None = None,
) -> list[ArtifactStore]:
    """Instantiate configured artifact stores for the requested backend mode.

    Args:
        backend: ``auto`` (all configured), ``hf``, ``drive``, or ``both``.
        hf_token: HuggingFace Hub token.
        hf_repo: HuggingFace Hub repo ID.
        drive_dir: Google Drive or local directory path.
        hf_repo_type: HuggingFace repository type (default ``model``).
        hf_api: Optional injectable HF API client for tests.

    Returns:
        Non-empty list of configured ``ArtifactStore`` instances.

    Raises:
        ValueError: If required configuration for the requested backend is missing.
    """
    hf_ready = bool(hf_repo and (hf_token or hf_api is not None))
    drive_ready = drive_dir is not None

    stores: list[ArtifactStore] = []
    if backend in ("hf", "both") or (backend == "auto" and hf_ready):
        if not hf_repo:
            raise ValueError("MEMO2_HF_REPO must be set for HF Hub sync.")
        stores.append(
            HFHubStore(
                repo_id=hf_repo,
                token=hf_token,
                repo_type=hf_repo_type,
                api=hf_api,
            )
        )

    if backend in ("drive", "both") or (backend == "auto" and drive_ready):
        if drive_dir is None:
            raise ValueError(
                "MEMO2_DRIVE_DIR (or --drive-dir) must be set for Drive sync."
            )
        stores.append(LocalDirectoryStore(root=drive_dir, backend_name="drive"))

    if not stores:
        raise ValueError(
            "No sync backend configured. Set HF_TOKEN + MEMO2_HF_REPO "
            "and/or MEMO2_DRIVE_DIR (or --drive-dir)."
        )
    return stores


def push_artifacts(
    stores: list[ArtifactStore],
    remote_prefix: str = "artifacts",
    checkpoint_dir: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    include_mlruns: bool = True,
) -> list[SyncResult]:
    """Upload checkpoint files and/or an MLflow SQLite snapshot to every store.

    Args:
        stores: Target artifact stores.
        remote_prefix: Remote path prefix for this artifact bundle.
        checkpoint_dir: Optional checkpoint directory to upload.
        mlflow_tracking_uri: Optional SQLite tracking URI to snapshot and upload.
        include_mlruns: Whether to upload sibling ``mlruns`` directory if present.

    Returns:
        List of ``SyncResult`` objects, one per store.

    Raises:
        ValueError: If neither ``checkpoint_dir`` nor a valid SQLite DB is present.
    """
    prefix = _validate_rel_path(remote_prefix).as_posix()
    db_path = parse_sqlite_uri(mlflow_tracking_uri) if mlflow_tracking_uri else None
    has_db = db_path is not None and db_path.exists()
    if checkpoint_dir is None and not has_db:
        raise ValueError(
            "Nothing to push: provide --checkpoint-dir and/or an existing SQLite MLflow DB."
        )

    results: list[SyncResult] = []
    with tempfile.TemporaryDirectory(prefix="memo2_push_") as tmp:
        tmp_dir = Path(tmp)
        db_snapshot: Path | None = None
        if has_db and db_path is not None:
            db_snapshot = snapshot_sqlite_db(db_path, tmp_dir / db_path.name)

        mlruns_dir: Path | None = None
        if include_mlruns and db_path is not None:
            candidate = db_path.parent / "mlruns"
            if candidate.is_dir() and any(p.is_file() for p in candidate.rglob("*")):
                mlruns_dir = candidate

        for store in stores:
            ckpt_files: list[str] = []
            if checkpoint_dir is not None:
                ckpt_files = store.upload_dir(checkpoint_dir, f"{prefix}/checkpoint")

            db_synced = False
            if db_snapshot is not None and db_path is not None:
                store.upload_file(db_snapshot, f"{prefix}/mlflow/{db_path.name}")
                db_synced = True

            mlruns_files: list[str] = []
            if mlruns_dir is not None:
                mlruns_files = store.upload_dir(mlruns_dir, f"{prefix}/mlflow/mlruns")

            logger.info(
                "Pushed artifacts to %s (%s): ckpt=%d files, mlflow_db=%s, mlruns=%d files.",
                store.name,
                prefix,
                len(ckpt_files),
                db_synced,
                len(mlruns_files),
            )
            results.append(
                SyncResult(
                    backend=store.name,
                    remote_prefix=prefix,
                    checkpoint_files=ckpt_files,
                    mlflow_db_synced=db_synced,
                    mlruns_files=mlruns_files,
                )
            )
    return results


def pull_artifacts(
    store: ArtifactStore,
    remote_prefix: str = "artifacts",
    checkpoint_dir: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_db_filename: str = "mlflow.db",
    mlruns_dir: Path | None = None,
) -> SyncResult:
    """Download checkpoint files and/or an MLflow SQLite snapshot from a store.

    Args:
        store: Source artifact store.
        remote_prefix: Remote path prefix to restore from.
        checkpoint_dir: Local destination directory for checkpoint files.
        mlflow_tracking_uri: Local SQLite tracking URI to restore into.
        mlflow_db_filename: Remote DB filename under ``{prefix}/mlflow/``.
        mlruns_dir: Optional local destination directory for ``mlruns``.

    Returns:
        ``SyncResult`` describing downloaded artifacts.

    Raises:
        ValueError: If no destination target is specified.
    """
    prefix = _validate_rel_path(remote_prefix).as_posix()
    db_dest = parse_sqlite_uri(mlflow_tracking_uri) if mlflow_tracking_uri else None
    if checkpoint_dir is None and db_dest is None and mlruns_dir is None:
        raise ValueError(
            "Nothing to pull: specify --checkpoint-dir, a SQLite tracking URI, or --mlruns-dir."
        )

    ckpt_files: list[str] = []
    if checkpoint_dir is not None:
        ckpt_files = store.download_dir(f"{prefix}/checkpoint", checkpoint_dir)

    db_synced = False
    if db_dest is not None:
        with tempfile.TemporaryDirectory(prefix="memo2_pull_") as tmp:
            downloaded_db = store.download_file(
                f"{prefix}/mlflow/{mlflow_db_filename}",
                Path(tmp) / mlflow_db_filename,
            )
            restore_sqlite_db(downloaded_db, db_dest)
        db_synced = True

    mlruns_files: list[str] = []
    if mlruns_dir is not None:
        mlruns_files = store.download_dir(f"{prefix}/mlflow/mlruns", mlruns_dir)

    return SyncResult(
        backend=store.name,
        remote_prefix=prefix,
        checkpoint_files=ckpt_files,
        mlflow_db_synced=db_synced,
        mlruns_files=mlruns_files,
    )


def run_sync_smoke_test(
    stores: list[ArtifactStore],
    remote_prefix: str | None = None,
    experiment_name: str = "memo2-sync-smoke",
) -> SmokeTestReport:
    """Verify round-trip upload/download of a dummy checkpoint and MLflow SQLite run.

    Creates a deterministic dummy adapter checkpoint and logs an isolated MLflow run
    inside a temporary directory, pushes both to every configured store, downloads them
    into a clean directory, and validates byte-level checksums plus MLflow DB queries.

    Args:
        stores: Artifact stores to verify.
        remote_prefix: Optional remote prefix (defaults to unique smoke-test path).
        experiment_name: MLflow experiment name used for the synthetic run.

    Returns:
        ``SmokeTestReport`` detailing verification outcomes per store.
    """
    import mlflow

    tag = uuid.uuid4().hex[:10]
    base_prefix = _validate_rel_path(
        remote_prefix or f"smoke_tests/ffb02_{tag}"
    ).as_posix()

    results: list[StoreSmokeResult] = []
    with tempfile.TemporaryDirectory(prefix="memo2_smoke_") as tmp:
        tmp_root = Path(tmp)
        src_ckpt = tmp_root / "src_ckpt"
        src_ckpt.mkdir(parents=True, exist_ok=True)
        (src_ckpt / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 32,
                    "lora_alpha": 64,
                    "smoke_tag": tag,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (src_ckpt / "dummy_adapter.bin").write_bytes(
            f"memo2-dummy-checkpoint-{tag}".encode()
        )
        expected_hashes = {
            p.relative_to(src_ckpt).as_posix(): _sha256_file(p)
            for p in sorted(src_ckpt.rglob("*"))
            if p.is_file()
        }

        src_db = tmp_root / "src_mlflow" / "mlflow.db"
        src_db.parent.mkdir(parents=True, exist_ok=True)
        src_uri = f"sqlite:///{src_db}"
        src_mlartifacts = tmp_root / "src_mlartifacts"
        src_mlartifacts.mkdir(parents=True, exist_ok=True)
        artifact_file = tmp_root / "smoke_artifact.txt"
        artifact_file.write_text(f"smoke_tag={tag}\n", encoding="utf-8")

        client = mlflow.tracking.MlflowClient(tracking_uri=src_uri)
        exp_id = client.create_experiment(
            name=f"{experiment_name}-{tag}",
            artifact_location=src_mlartifacts.as_uri(),
        )
        run = client.create_run(experiment_id=exp_id, run_name=f"smoke-{tag}")
        run_id = str(run.info.run_id)
        client.log_param(run_id, "smoke_tag", tag)
        client.log_param(run_id, "task", "FFB-02")
        client.log_metric(run_id, "smoke_metric", 1.0)
        client.log_artifact(run_id, str(artifact_file))
        client.set_terminated(run_id, status="FINISHED")

        for store in stores:
            store_prefix = f"{base_prefix}/{store.name}"
            push_artifacts(
                stores=[store],
                remote_prefix=store_prefix,
                checkpoint_dir=src_ckpt,
                mlflow_tracking_uri=src_uri,
                include_mlruns=False,
            )

            dst_ckpt = tmp_root / f"dst_ckpt_{store.name}"
            dst_db = tmp_root / f"dst_mlflow_{store.name}" / "mlflow.db"
            pull_artifacts(
                store=store,
                remote_prefix=store_prefix,
                checkpoint_dir=dst_ckpt,
                mlflow_tracking_uri=f"sqlite:///{dst_db}",
                mlflow_db_filename=src_db.name,
                mlruns_dir=None,
            )

            actual_hashes = {
                p.relative_to(dst_ckpt).as_posix(): _sha256_file(p)
                for p in sorted(dst_ckpt.rglob("*"))
                if p.is_file()
            }
            ckpt_ok = actual_hashes == expected_hashes

            restored_client = mlflow.tracking.MlflowClient(
                tracking_uri=f"sqlite:///{dst_db}"
            )
            restored_run = restored_client.get_run(run_id)
            mlflow_ok = (
                restored_run.data.params.get("smoke_tag") == tag
                and restored_run.data.params.get("task") == "FFB-02"
                and restored_run.data.metrics.get("smoke_metric") == 1.0
            )
            results.append(
                StoreSmokeResult(
                    backend=store.name,
                    remote_prefix=store_prefix,
                    checkpoint_verified=ckpt_ok,
                    mlflow_run_verified=mlflow_ok,
                    verified_files=sorted(actual_hashes.keys()),
                    run_id=run_id,
                )
            )

    passed = all(r.checkpoint_verified and r.mlflow_run_verified for r in results)
    return SmokeTestReport(passed=passed, results=results)
