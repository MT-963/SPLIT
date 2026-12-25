"""Checkpoint hash verification against the backbone registry and a lock file.

For files with a registry sha256, a mismatch is an error. For files with sha256: null (fairseq
releases publish no hash), the first verified download records size and sha256 in
registries/checkpoint_lock.json; later runs must match it.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .protocol import sha256_file


class ChecksumError(RuntimeError):
    pass


def verify_file(backbone: dict, file_name: str, local_path: str | Path, lock_path: str | Path) -> dict:
    local_path = Path(local_path)
    lock_path = Path(lock_path)
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    entry = next((f for f in backbone.get("files", []) if f["name"] == file_name), None)
    if entry is None:
        raise ChecksumError(f"{file_name} is not listed for backbone {backbone['id']}")
    size = local_path.stat().st_size
    digest = sha256_file(local_path)
    key = f"{backbone['id']}/{file_name}"

    if entry.get("sha256"):
        if digest != entry["sha256"]:
            raise ChecksumError(f"{key}: sha256 {digest} != registry {entry['sha256']}")
        if entry.get("bytes") and size != entry["bytes"]:
            raise ChecksumError(f"{key}: size {size} != registry {entry['bytes']}")
        status = "matches_registry"
    elif key in lock:
        if digest != lock[key]["sha256"]:
            raise ChecksumError(f"{key}: sha256 {digest} != locked {lock[key]['sha256']}")
        status = "matches_lock"
    else:
        lock[key] = {"sha256": digest, "bytes": size,
                     "source": backbone.get("url") or backbone.get("repo"),
                     "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True))
        status = "recorded_first_download"
    return {"key": key, "sha256": digest, "bytes": size, "status": status}
