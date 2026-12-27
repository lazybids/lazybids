import os
import re
from pathlib import Path


def camel_to_snake(name: str) -> str:
    name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def dict_camel_to_snake(in_dict: dict) -> dict:
    out_dict = {}
    for k, v in in_dict.items():
        out_dict[camel_to_snake(k)] = v
    return out_dict


def get_vars_from_path(path: Path) -> dict:
    """Parse BIDS entities without requiring the path to exist."""
    result = {}
    name, _ = get_basename_extension(path)
    for part in name.split("_"):
        key, sep, value = part.partition("-")
        if not sep:
            key, value = "suffix", key
        if not key or not value or "-" in value:
            raise ValueError(f"Invalid entity {part!r}")
        if key in ("sub", "ses"):
            key = {"sub": "participant_id", "ses": "session_id"}[key]
            value = part
        if key in result:
            raise ValueError(f"Duplicate entity {key}")
        result[key] = value
    return result


def get_basename_extension(file):
    fname, ext = os.path.splitext(file)
    if ext == ".gz":
        fname, ext = os.path.splitext(fname)
    basename = os.path.basename(fname)
    return basename, ext
