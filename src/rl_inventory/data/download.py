"""Download the raw M5 files from Kaggle into ``data/raw/`` (plan Section 1.3).

The download is idempotent. ``data/raw/MANIFEST.json`` records the size and SHA-256 of
every file this module fetched; a file that is present and still matches its manifest
entry is skipped. A file that is missing, changed, or not in the manifest is fetched
again.

The ``kaggle`` package is imported only when a real download is needed, so the rest of
the pipeline runs without it.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import shutil
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

MANIFEST_NAME = "MANIFEST.json"
_HASH_CHUNK_BYTES = 1 << 20
_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403


class DownloadError(RuntimeError):
    """Base class for download failures with a message meant for the user."""


class KaggleCredentialsError(DownloadError):
    """Raised when no Kaggle API credentials are configured or they are rejected."""


class KaggleRulesError(DownloadError):
    """Raised when Kaggle refuses the download because the rules were not accepted."""


class KaggleClient(Protocol):
    """The part of ``kaggle.api.KaggleApi`` this module uses."""

    def competition_download_file(
        self,
        competition: str,
        file_name: str,
        *,
        path: str | None = None,
        force: bool = False,
        quiet: bool = False,
    ) -> None:
        """Download one competition file into ``path`` (large files arrive zipped)."""


@dataclass(frozen=True)
class FileRecord:
    """Size and checksum of one downloaded file."""

    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class DownloadReport:
    """Which files were fetched and which were already up to date."""

    downloaded: tuple[str, ...]
    skipped: tuple[str, ...]


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> FileRecord:
    """Measure a file's size and SHA-256."""
    return FileRecord(size_bytes=path.stat().st_size, sha256=sha256_file(path))


def read_manifest(raw_dir: Path) -> dict[str, FileRecord]:
    """Read ``MANIFEST.json`` from ``raw_dir``; a missing or unreadable one is empty."""
    path = raw_dir / MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        files: Mapping[str, Mapping[str, Any]] = data["files"]
        return {
            name: FileRecord(size_bytes=int(rec["size_bytes"]), sha256=str(rec["sha256"]))
            for name, rec in files.items()
        }
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("ignoring unreadable %s (%s); files will be re-checked", path, exc)
        return {}


def write_manifest(raw_dir: Path, competition: str, records: Mapping[str, FileRecord]) -> Path:
    """Write ``MANIFEST.json`` atomically and return its path."""
    payload = {
        "competition": competition,
        "files": {
            name: {"size_bytes": rec.size_bytes, "sha256": rec.sha256}
            for name, rec in sorted(records.items())
        },
    }
    path = raw_dir / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def is_up_to_date(path: Path, record: FileRecord | None) -> bool:
    """Whether ``path`` exists and matches its manifest record (size first, then hash)."""
    if record is None or not path.is_file():
        return False
    if path.stat().st_size != record.size_bytes:
        return False
    return sha256_file(path) == record.sha256


def kaggle_config_dir(env: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """Directory kaggle reads credentials from: ``$KAGGLE_CONFIG_DIR`` or ``~/.kaggle``."""
    env = os.environ if env is None else env
    configured = env.get("KAGGLE_CONFIG_DIR")
    if configured:
        return Path(configured)
    return (home or Path.home()) / ".kaggle"


def check_credentials(env: Mapping[str, str] | None = None, home: Path | None = None) -> None:
    """Fail early, with setup steps, if no Kaggle credentials are configured.

    Accepts ``KAGGLE_USERNAME`` plus ``KAGGLE_KEY``, ``KAGGLE_API_TOKEN``, or a
    ``kaggle.json`` or ``access_token`` file in the Kaggle config directory.

    Raises:
        KaggleCredentialsError: If none of those is present.
    """
    env = os.environ if env is None else env
    if env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"):
        return
    if env.get("KAGGLE_API_TOKEN"):
        return
    config_dir = kaggle_config_dir(env, home)
    if (config_dir / "kaggle.json").is_file() or (config_dir / "access_token").is_file():
        return
    msg = (
        f"Kaggle credentials not found: {config_dir / 'kaggle.json'} is missing. "
        "Create an API token at https://www.kaggle.com/settings (API section), save the "
        f"downloaded kaggle.json to {config_dir}, and restrict it to your user "
        "(chmod 600 on Linux/macOS). KAGGLE_USERNAME and KAGGLE_KEY environment "
        "variables also work."
    )
    raise KaggleCredentialsError(msg)


def make_kaggle_client() -> KaggleClient:
    """Import the kaggle package and return an authenticated API client.

    Older kaggle releases (1.x, used on Python 3.10) authenticate when the package is
    imported and raise ``OSError`` there if no credentials are found, so the import is
    guarded the same way as :meth:`authenticate`.

    Raises:
        DownloadError: If the kaggle package is not installed.
        KaggleCredentialsError: If kaggle rejects or cannot find the credentials.
    """
    auth_msg = "Kaggle authentication failed; check the credentials in ~/.kaggle/kaggle.json"
    try:
        module = importlib.import_module("kaggle.api.kaggle_api_extended")
    except ImportError as exc:
        msg = "the kaggle package is not installed; run `make install`"
        raise DownloadError(msg) from exc
    except OSError as exc:
        raise KaggleCredentialsError(f"{auth_msg} ({exc})") from exc
    api = module.KaggleApi()
    try:
        api.authenticate()
    except (SystemExit, OSError) as exc:  # kaggle 2.x calls exit(1) on failure
        raise KaggleCredentialsError(auth_msg) from exc
    client: KaggleClient = api
    return client


def unzip_if_needed(raw_dir: Path, name: str) -> None:
    """Extract ``name`` from ``name.zip`` if Kaggle delivered the file zipped.

    Kaggle wraps large competition files in a zip archive. Only the member whose base
    name equals ``name`` is extracted, written directly to ``raw_dir / name``, and the
    archive is then deleted.

    Raises:
        DownloadError: If the archive does not contain ``name``.
    """
    target = raw_dir / name
    archive = raw_dir / f"{name}.zip"
    if target.is_file() or not archive.is_file():
        return
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if Path(m.filename).name == name and not m.is_dir()]
        if not members:
            msg = f"{archive} does not contain {name}"
            raise DownloadError(msg)
        tmp = target.with_name(target.name + ".part")
        with zf.open(members[0]) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(target)
    archive.unlink()


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    for value in (getattr(response, "status_code", None), getattr(exc, "status", None)):
        if isinstance(value, int):
            return value
    text = str(exc)
    if "403" in text or "Forbidden" in text:
        return _HTTP_FORBIDDEN
    if "401" in text or "Unauthorized" in text:
        return _HTTP_UNAUTHORIZED
    return None


def _translate_error(exc: Exception, competition: str, rules_url: str) -> DownloadError:
    status = _http_status(exc)
    if status == _HTTP_FORBIDDEN:
        msg = (
            f"Kaggle refused the download (HTTP 403). Accept the {competition} "
            f"competition rules while signed in at {rules_url}, then run this again."
        )
        return KaggleRulesError(msg)
    if status == _HTTP_UNAUTHORIZED:
        msg = "Kaggle rejected the credentials (HTTP 401); create a new API token"
        return KaggleCredentialsError(msg)
    return DownloadError(f"download from Kaggle failed: {exc}")


def download_m5(
    raw_dir: Path,
    competition: str,
    files: Sequence[str],
    *,
    rules_url: str,
    client_factory: Callable[[], KaggleClient] = make_kaggle_client,
    credential_check: Callable[[], None] = check_credentials,
) -> DownloadReport:
    """Download the M5 files that are missing or changed and update the manifest.

    Credentials are checked, and the client created, only if at least one file needs
    fetching, so a complete ``data/raw/`` works offline.

    Args:
        raw_dir: Destination directory; created if missing.
        competition: Kaggle competition slug.
        files: File names to fetch from the competition.
        rules_url: Shown to the user if the rules have not been accepted.
        client_factory: Returns an authenticated Kaggle client (mocked in tests).
        credential_check: Raises if no credentials are configured (mocked in tests).

    Raises:
        KaggleCredentialsError: If credentials are missing or rejected.
        KaggleRulesError: If the competition rules have not been accepted.
        DownloadError: For any other download failure.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(raw_dir)
    pending = [name for name in files if not is_up_to_date(raw_dir / name, manifest.get(name))]
    skipped = tuple(name for name in files if name not in pending)
    for name in skipped:
        logger.info("%s is up to date (matches %s); skipping", name, MANIFEST_NAME)
    if not pending:
        return DownloadReport(downloaded=(), skipped=skipped)

    credential_check()
    client = client_factory()
    for name in pending:
        logger.info("downloading %s from Kaggle competition %s", name, competition)
        try:
            client.competition_download_file(
                competition, name, path=str(raw_dir), force=True, quiet=True
            )
        except Exception as exc:
            raise _translate_error(exc, competition, rules_url) from exc
        unzip_if_needed(raw_dir, name)
        path = raw_dir / name
        if not path.is_file():
            msg = f"Kaggle reported success but {path} was not written"
            raise DownloadError(msg)
        manifest[name] = file_record(path)
        write_manifest(raw_dir, competition, manifest)
        logger.info("saved %s (%d bytes)", path, manifest[name].size_bytes)
    return DownloadReport(downloaded=tuple(pending), skipped=skipped)
