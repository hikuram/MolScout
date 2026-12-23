"""Drive transport shared by the GUI and the standalone runner (stdlib only)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INPUT_MARKER = "COLAB_INPUT.json"
RESULT_MARKER = "COLAB_READY.json"
REQUEST = "execution_request.json"
STATUS = "execution_status.json"
RESULT_FILES = (REQUEST, STATUS, "stdout.log", "worker_environment.json",
                "worker_config.json", "refinement_launch.json", "run_output")


class IncompleteTransfer(Exception):
    """Drive still lacks a consistent copy. Leave the source untouched."""


def identity(request):
    return {k: request[k] for k in ("session_id", "job_id", "request_id")}


def transfer_name(request):
    return "__".join(identity(request).values())


def read_marker(bundle: Path, stage: str) -> dict:
    marker = INPUT_MARKER if stage == "pending" else RESULT_MARKER
    try:
        data = json.loads((bundle / marker).read_text(encoding="utf-8"))
        if (data["stage"] == stage and all(identity(data).values())
                and transfer_name(data) == bundle.name and data["size"] > 0 and data["sha256"]):
            return data
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        pass
    raise IncompleteTransfer(f"Waiting for a valid {marker} for {bundle.name}")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(source: Path, archive: Path, request: dict, stage: str) -> dict:
    """Compute the expected size and digest on the sender's local disk."""
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as output:
        for path in sorted(source.rglob("*")):
            rel = path.relative_to(source)
            if stage != "pending" and rel.parts[0] not in RESULT_FILES:
                continue
            if path.is_symlink():
                raise ValueError(f"Cannot transfer symbolic link {rel}")
            output.write(path, rel.as_posix())
    return {**identity(request), "stage": stage, "size": archive.stat().st_size,
            "sha256": _digest(archive)}


def unpack(bundle: Path, marker: dict, target: Path) -> dict:
    """Verify a local snapshot before extracting it into a private staging directory."""
    name = "input.zip" if marker["stage"] == "pending" else "result.zip"
    src = bundle / name
    local = target.parent / name
    try:
        if src.stat().st_size != marker["size"]:
            raise IncompleteTransfer(f"Waiting for {name}")
        shutil.copyfile(src, local)
    except FileNotFoundError as exc:
        raise IncompleteTransfer(f"Waiting for {name}") from exc
    if _digest(local) != marker["sha256"]:
        raise IncompleteTransfer(f"Checksum mismatch for {name}")
    with ZipFile(local) as data:
        for entry in data.namelist():
            if entry.startswith("/") or ".." in Path(entry).parts or "\\" in entry:
                raise ValueError(f"Invalid archive member {entry!r}")
        data.extractall(target)
    req = json.loads((target / REQUEST).read_text(encoding="utf-8"))
    if identity(req) != identity(marker):
        raise ValueError("Request and transport IDs disagree")
    return req
