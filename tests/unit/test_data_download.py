"""Tests for rl_inventory.data.download. The Kaggle API is always mocked."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

from rl_inventory.data import download as dl
from rl_inventory.data.download import (
    MANIFEST_NAME,
    DownloadError,
    FileRecord,
    KaggleCredentialsError,
    KaggleRulesError,
    check_credentials,
    download_m5,
    make_kaggle_client,
    read_manifest,
    unzip_if_needed,
)

COMPETITION = "m5-forecasting-accuracy"
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"
FILES = ("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv")
CONTENT = {name: f"{name} contents\n".encode() * 3 for name in FILES}


class FakeKaggle:
    """Stands in for KaggleApi: writes known bytes, optionally zipped, or raises."""

    def __init__(
        self, *, zipped: frozenset[str] = frozenset(), error: Exception | None = None
    ) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.zipped = zipped
        self.error = error
        self.write = True

    def competition_download_file(self, competition: str, file_name: str, **kwargs: Any) -> None:
        self.calls.append((competition, file_name, kwargs))
        if self.error is not None:
            raise self.error
        if not self.write:
            return
        out = Path(kwargs["path"])
        if file_name in self.zipped:
            with zipfile.ZipFile(out / f"{file_name}.zip", "w") as zf:
                zf.writestr(file_name, CONTENT[file_name])
        else:
            (out / file_name).write_bytes(CONTENT[file_name])

    @property
    def fetched(self) -> list[str]:
        return [name for _, name, _ in self.calls]


class Recorder:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self) -> None:
        self.count += 1


def _run(raw: Path, client: FakeKaggle, check: Recorder | None = None) -> dl.DownloadReport:
    return download_m5(
        raw,
        COMPETITION,
        FILES,
        rules_url=RULES_URL,
        client_factory=lambda: client,
        credential_check=check or Recorder(),
    )


def test_first_run_downloads_and_writes_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    client = FakeKaggle()
    report = _run(raw, client)
    assert report.downloaded == FILES
    assert report.skipped == ()
    assert client.fetched == list(FILES)
    _, _, kwargs = client.calls[0]
    assert kwargs == {"path": str(raw), "force": True, "quiet": True}

    manifest = json.loads((raw / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["competition"] == COMPETITION
    for name in FILES:
        rec = manifest["files"][name]
        assert rec["size_bytes"] == len(CONTENT[name])
        assert rec["sha256"] == hashlib.sha256(CONTENT[name]).hexdigest()


def test_second_run_skips_without_touching_kaggle(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _run(raw, FakeKaggle())
    client, check = FakeKaggle(), Recorder()
    report = _run(raw, client, check)
    assert report.downloaded == ()
    assert report.skipped == FILES
    assert client.calls == []
    assert check.count == 0  # no credentials needed when nothing is fetched


def test_changed_file_is_fetched_again(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _run(raw, FakeKaggle())
    target = raw / "sell_prices.csv"
    original = target.read_bytes()
    target.write_bytes(original[:-1] + b"X")  # same size, different hash
    client = FakeKaggle()
    report = _run(raw, client)
    assert client.fetched == ["sell_prices.csv"]
    assert report.skipped == ("calendar.csv", "sales_train_evaluation.csv")
    assert target.read_bytes() == original


def test_truncated_file_is_fetched_again(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _run(raw, FakeKaggle())
    (raw / "calendar.csv").write_bytes(b"short")
    client = FakeKaggle()
    _run(raw, client)
    assert client.fetched == ["calendar.csv"]


def test_existing_file_without_manifest_entry_is_fetched(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "calendar.csv").write_bytes(CONTENT["calendar.csv"])
    client = FakeKaggle()
    _run(raw, client)
    assert client.fetched == list(FILES)


def test_unreadable_manifest_is_ignored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert read_manifest(raw) == {}
    assert "ignoring unreadable" in caplog.text
    (raw / MANIFEST_NAME).write_text('{"files": {"a": {"size_bytes": 1}}}', encoding="utf-8")
    assert read_manifest(raw) == {}


def test_read_manifest_round_trip(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _run(raw, FakeKaggle())
    manifest = read_manifest(raw)
    assert set(manifest) == set(FILES)
    assert isinstance(manifest["calendar.csv"], FileRecord)


def test_zipped_download_is_extracted(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    client = FakeKaggle(zipped=frozenset({"sell_prices.csv"}))
    _run(raw, client)
    assert (raw / "sell_prices.csv").read_bytes() == CONTENT["sell_prices.csv"]
    assert not (raw / "sell_prices.csv.zip").exists()


def test_zip_without_expected_member(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
        zf.writestr("other.csv", b"x")
    with pytest.raises(DownloadError, match=r"does not contain a\.csv"):
        unzip_if_needed(tmp_path, "a.csv")


def test_unzip_ignores_nested_paths(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
        zf.writestr("../../a.csv", b"payload")
    unzip_if_needed(tmp_path, "a.csv")
    assert (tmp_path / "a.csv").read_bytes() == b"payload"
    assert not (tmp_path.parent.parent / "a.csv").exists()


def test_unzip_noop_when_file_present(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_bytes(b"kept")
    unzip_if_needed(tmp_path, "a.csv")
    assert (tmp_path / "a.csv").read_bytes() == b"kept"


class HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"status {status}")
        self.response = types.SimpleNamespace(status_code=status)


@pytest.mark.parametrize(
    ("error", "expected", "match"),
    [
        (HttpError(403), KaggleRulesError, "Accept the m5-forecasting-accuracy"),
        (RuntimeError("403 Client Error: Forbidden"), KaggleRulesError, re.escape(RULES_URL)),
        (HttpError(401), KaggleCredentialsError, "HTTP 401"),
        (RuntimeError("401 Unauthorized"), KaggleCredentialsError, "new API token"),
        (RuntimeError("connection reset"), DownloadError, "connection reset"),
    ],
)
def test_kaggle_errors_are_translated(
    tmp_path: Path, error: Exception, expected: type[Exception], match: str
) -> None:
    with pytest.raises(expected, match=match):
        _run(tmp_path / "raw", FakeKaggle(error=error))


def test_error_with_status_attribute(tmp_path: Path) -> None:
    error = RuntimeError("boom")
    error.status = 403  # type: ignore[attr-defined]
    with pytest.raises(KaggleRulesError):
        _run(tmp_path / "raw", FakeKaggle(error=error))


def test_missing_file_after_download(tmp_path: Path) -> None:
    client = FakeKaggle()
    client.write = False
    with pytest.raises(DownloadError, match="was not written"):
        _run(tmp_path / "raw", client)


def test_missing_credentials_stop_before_client(tmp_path: Path) -> None:
    def no_creds() -> None:
        check_credentials(env={}, home=tmp_path)

    def factory() -> FakeKaggle:
        raise AssertionError("client must not be created")

    with pytest.raises(KaggleCredentialsError) as exc:
        download_m5(
            tmp_path / "raw",
            COMPETITION,
            FILES,
            rules_url=RULES_URL,
            client_factory=factory,
            credential_check=no_creds,
        )
    message = str(exc.value)
    assert str(tmp_path / ".kaggle" / "kaggle.json") in message
    assert "https://www.kaggle.com/settings" in message


@pytest.mark.parametrize(
    "env",
    [
        {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"},
        {"KAGGLE_API_TOKEN": "t"},
    ],
)
def test_credentials_from_env(tmp_path: Path, env: dict[str, str]) -> None:
    check_credentials(env=env, home=tmp_path)


@pytest.mark.parametrize("filename", ["kaggle.json", "access_token"])
def test_credentials_from_file(tmp_path: Path, filename: str) -> None:
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle" / filename).write_text("{}", encoding="utf-8")
    check_credentials(env={}, home=tmp_path)


def test_credentials_from_config_dir(tmp_path: Path) -> None:
    (tmp_path / "kaggle.json").write_text("{}", encoding="utf-8")
    check_credentials(env={"KAGGLE_CONFIG_DIR": str(tmp_path)}, home=tmp_path / "nowhere")
    with pytest.raises(KaggleCredentialsError):
        check_credentials(env={"KAGGLE_USERNAME": "only-user"}, home=tmp_path / "nowhere")


def _fake_kaggle_module(monkeypatch: pytest.MonkeyPatch, authenticate: Any) -> None:
    api_cls = type("KaggleApi", (), {"authenticate": authenticate})
    extended = types.ModuleType("kaggle.api.kaggle_api_extended")
    extended.KaggleApi = api_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle", types.ModuleType("kaggle"))
    monkeypatch.setitem(sys.modules, "kaggle.api", types.ModuleType("kaggle.api"))
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", extended)


def test_make_kaggle_client_authenticates(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _fake_kaggle_module(monkeypatch, lambda self: calls.append("auth"))
    client = make_kaggle_client()
    assert type(client).__name__ == "KaggleApi"
    assert calls == ["auth"]


def test_make_kaggle_client_converts_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: object) -> None:
        raise SystemExit(1)

    _fake_kaggle_module(monkeypatch, fail)
    with pytest.raises(KaggleCredentialsError, match="authentication failed"):
        make_kaggle_client()


@pytest.mark.parametrize(
    ("error", "expected", "match"),
    [
        (ImportError("no kaggle"), DownloadError, "not installed"),
        (OSError("Could not find kaggle.json"), KaggleCredentialsError, "Could not find"),
    ],
)
def test_make_kaggle_client_import_failures(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception], match: str
) -> None:
    def boom(name: str) -> None:
        raise error

    monkeypatch.setattr(dl.importlib, "import_module", boom)
    with pytest.raises(expected, match=match):
        make_kaggle_client()
