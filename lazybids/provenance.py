"""Read-only inventory of a BIDS tree. No absolute host paths in the manifest."""

import json
from hashlib import file_digest
from pathlib import Path


def validate(folder):
    root = Path(folder)
    errors = []
    try:
        description = json.loads((root / "dataset_description.json").read_text())
    except (OSError, ValueError):
        return ["Missing or unreadable dataset_description.json"]
    for field in ("Name", "BIDSVersion"):
        if not isinstance(description, dict) or not description.get(field):
            errors.append(f"Missing {field}")
    if not any(path.is_dir() for path in root.glob("sub-*")):
        errors.append("No subject directories")
    return errors


def manifest(folder):
    root = Path(folder)
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Snapshots require a tree without symbolic links")
        if not path.is_file():
            continue
        before = path.stat()
        with path.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("A file changed during capture")
        files.append(
            {"path": path.relative_to(root).as_posix(), "bytes": before.st_size, "sha256": checksum}
        )
    return {"schema": 1, "files": files}
