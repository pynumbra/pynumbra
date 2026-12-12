# SPDX-License-Identifier: Apache-2.0
"""Optional TCIA (``.tcia``) manifest retrieval via ``tcia-data-retriever``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.errors import InputError, UnsupportedInputError

__all__ = [
    "TCIA_DATA_POLICY_URL",
    "TCIA_MANIFEST_SUFFIXES",
    "TciaDirectoryMode",
    "TciaDownloadResult",
    "TciaProgressMode",
    "default_tcia_output_dir",
    "download_tcia_manifest",
    "is_tcia_manifest",
]

TCIA_DATA_POLICY_URL = "https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/"
TCIA_MANIFEST_SUFFIXES: frozenset[str] = frozenset(
    {".tcia", ".csv", ".tsv", ".xlsx", ".s5cmd", ".json", ".jsonld"}
)

TciaDirectoryMode = Literal["descriptive", "classic"]
TciaProgressMode = Literal["auto", "plain", "terminal"]


def is_tcia_manifest(path: str | Path) -> bool:
    """Return ``True`` if ``path`` has a TCIA Data Retriever manifest suffix.

    Recognizes ``.tcia``, ``.csv``, ``.tsv``, ``.xlsx``, ``.s5cmd``, ``.json``,
    and ``.jsonld`` (Croissant) manifests supported by ``tcia-data-retriever``.
    """
    return Path(path).suffix.lower() in TCIA_MANIFEST_SUFFIXES


@dataclass(frozen=True)
class TciaDownloadResult:
    """Summary of a completed TCIA Data Retriever download.

    Parameters
    ----------
    manifest_sha256 : str
        SHA-256 hex digest of the local manifest file.
    output_directory : pathlib.Path
        Local directory into which DICOM files were downloaded.
    status : str
        Completion status reported by TCIA Data Retriever (e.g., ``"success"``).
    total : int
        Total series/items listed in the transfer report.
    downloaded : int
        Number of items downloaded or verified.
    failed : int
        Number of failed items (zero on success).
    skip_existing : bool
        Whether existing local files were skipped.
    directory_mode : str
        Output folder layout mode (``"descriptive"`` or ``"classic"``).
    tdr_version : str | None
        Bundled ``tcia-data-retriever`` version string if available.
    """

    manifest_sha256: str
    output_directory: Path
    status: str
    total: int
    downloaded: int
    failed: int
    skip_existing: bool
    directory_mode: str
    tdr_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize a sanitized download summary without raw local paths or credentials."""
        return {
            "manifest_sha256": self.manifest_sha256,
            "status": self.status,
            "total": self.total,
            "downloaded": self.downloaded,
            "failed": self.failed,
            "skip_existing": self.skip_existing,
            "directory_mode": self.directory_mode,
            "tdr_version": self.tdr_version,
        }


def _import_tcia_data_retriever() -> Any:
    try:
        return importlib.import_module("tcia_data_retriever")
    except ImportError as exc:
        raise UnsupportedInputError(
            "TCIA manifest downloads require the optional 'tcia' extra. "
            'Install it with `uv sync --extra tcia` or `pip install "pynumbra[tcia]"`.'
        ) from exc


def default_tcia_output_dir(manifest: str | Path) -> Path:
    """Return the default sibling download directory for a ``.tcia`` manifest."""
    manifest_path = Path(manifest).expanduser()
    return manifest_path.parent / f"{manifest_path.stem}_dicom"


def download_tcia_manifest(
    manifest: str | Path,
    output_directory: str | Path | None = None,
    *,
    accept_data_policy: bool = True,
    credential_file: str | Path | None = None,
    processes: int = 8,
    max_retries: int = 3,
    skip_existing: bool = True,
    directory_mode: TciaDirectoryMode = "descriptive",
    progress: TciaProgressMode = "auto",
) -> TciaDownloadResult:
    """Download DICOM series from a local TCIA manifest using ``tcia-data-retriever``.

    Defaults to ``accept_data_policy=True`` because acquiring a ``.tcia`` manifest
    from TCIA already requires accepting TCIA's Data Usage Policies; pass
    ``accept_data_policy=False`` to explicitly block transfers. Credentials, if
    supplied for controlled collections, are passed only by file path for the
    single invocation and never stored in PyNumbra outputs.

    Parameters
    ----------
    manifest : str | pathlib.Path
        Path to a local ``.tcia`` (or TCIA-supported CSV/TSV) manifest file.
    output_directory : str | pathlib.Path | None, optional
        Destination directory for downloaded DICOM files (created if missing).
        Defaults to ``<manifest_dir>/<manifest_stem>_dicom``.
    accept_data_policy : bool, optional
        Confirm acceptance of TCIA's Data Usage Policies. Defaults to ``True``.
    credential_file : str | pathlib.Path | None, optional
        Optional path to a TCIA JSON credential file for restricted collections.
    processes : int, optional
        Number of parallel transfer workers (``>= 1``). Defaults to ``8``.
    max_retries : int, optional
        Maximum retry attempts per item (``>= 0``). Defaults to ``3``.
    skip_existing : bool, optional
        Skip already-downloaded files in ``output_directory``. Defaults to ``True``.
    directory_mode : Literal["descriptive", "classic"], optional
        Output folder hierarchy convention. Defaults to ``"descriptive"``.
    progress : Literal["auto", "plain", "terminal"], optional
        Progress output mode. Defaults to ``"auto"``.

    Returns
    -------
    TciaDownloadResult
        Validated summary of the completed transfer.

    Raises
    ------
    InputError
        If ``manifest`` or ``credential_file`` is invalid, ``accept_data_policy``
        is not ``True``, parameters are invalid, or the download fails.
    UnsupportedInputError
        If the optional ``tcia-data-retriever`` package is not installed.
    """
    manifest_path = Path(manifest).expanduser()
    if not manifest_path.exists():
        raise InputError(f"TCIA manifest file does not exist: {manifest_path}")
    if not manifest_path.is_file():
        raise InputError(f"TCIA manifest path is not a file: {manifest_path}")

    if accept_data_policy is not True:
        raise InputError(
            "Downloading from TCIA requires explicit acceptance of the TCIA Data Usage Policy "
            f"({TCIA_DATA_POLICY_URL}). Pass accept_data_policy=True (or --accept-data-policy)."
        )

    if type(processes) is not int or processes < 1:
        raise InputError("processes must be an integer >= 1.")
    if type(max_retries) is not int or max_retries < 0:
        raise InputError("max_retries must be an integer >= 0.")
    if directory_mode not in ("descriptive", "classic"):
        raise InputError(
            f"directory_mode must be 'descriptive' or 'classic', got {directory_mode!r}."
        )
    if progress not in ("auto", "plain", "terminal"):
        raise InputError(f"progress must be 'auto', 'plain', or 'terminal', got {progress!r}.")

    cred_path: Path | None = None
    if credential_file is not None:
        cred_path = Path(credential_file).expanduser()
        if not cred_path.is_file():
            raise InputError(f"TCIA credential file does not exist or is not a file: {cred_path}")

    tdr = _import_tcia_data_retriever()
    manifest_digest = sha256_file(manifest_path)

    target_dir = (
        default_tcia_output_dir(manifest_path)
        if output_directory is None
        else Path(output_directory).expanduser()
    )
    out_dir = target_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tdr_version: str | None = None
    try:
        raw_info: Any = tdr.build_info()
        if isinstance(raw_info, dict):
            info_dict = cast(dict[str, Any], raw_info)
            ver = info_dict.get("version")
            if isinstance(ver, str):
                tdr_version = ver
    except Exception:
        tdr_version = None

    raw_err_cls: Any = getattr(tdr, "DownloadError", RuntimeError)
    download_error_cls: type[BaseException] = (
        raw_err_cls
        if isinstance(raw_err_cls, type) and issubclass(raw_err_cls, BaseException)
        else RuntimeError
    )
    try:
        report: dict[str, Any] = tdr.download(
            manifest_path.resolve(),
            out_dir,
            accept_data_policy=True,
            credential_file=cred_path.resolve() if cred_path is not None else None,
            processes=processes,
            max_retries=max_retries,
            skip_existing=skip_existing,
            directory_mode=directory_mode,
            progress=progress,
        )
    except Exception as exc:
        if isinstance(exc, download_error_cls | ValueError | OSError):
            raise InputError(f"TCIA download failed: {exc}") from exc
        raise

    return TciaDownloadResult(
        manifest_sha256=manifest_digest,
        output_directory=out_dir,
        status=str(report.get("status", "unknown")),
        total=int(report.get("total", 0)),
        downloaded=int(report.get("downloaded", 0)),
        failed=int(report.get("failed", 0)),
        skip_existing=skip_existing,
        directory_mode=directory_mode,
        tdr_version=tdr_version,
    )
