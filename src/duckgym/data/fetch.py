"""Checksum-pinned downloads into ``~/.cache/duckgym/raw/<db>/``.

``sources.toml`` lists every file. The first fetch of a file records its byte count, sha256 and
retrieval date; later fetches enforce them. A file already on disk whose hash matches is a no-op.
FEC and WDI publish updates in place, so a mismatch stops the fetch unless ``accept_new_version`` is
set, which rewrites the entry.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from duckgym.paths import raw_dir

DEFAULT_SOURCES = Path(__file__).with_name("sources.toml")
USER_AGENT = "duckgym-fetch/0.1"
FILE_KEYS = ("name", "url", "bytes", "sha256", "retrieved")

SOURCES_HEADER = (
    "# Every file fetched by `duckgym fetch`, grouped by database.\n"
    "# bytes, sha256 and retrieved are written at first fetch and enforced afterwards.\n"
    "# Rewritten by `duckgym fetch --accept-new-version` when a publisher updates a file in place.\n"
)


class ChecksumMismatch(RuntimeError):
    pass


@dataclass
class FetchOutcome:
    name: str
    path: Path
    action: str  # "cached" | "downloaded" | "recorded" | "accepted-new-version"
    bytes: int
    sha256: str


def sources_path() -> Path:
    env = os.environ.get("DUCKGYM_SOURCES")
    return Path(env) if env else DEFAULT_SOURCES


def load_sources(path: Path | None = None) -> dict:
    with open(path or sources_path(), "rb") as f:
        return tomllib.load(f)


def _toml_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        esc = v.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{esc}"'
    raise TypeError(f"unsupported TOML value {v!r}")


def dump_sources(data: dict) -> str:
    """Serialize the sources structure: ``{db: {key: scalar, ..., "files": [{...}, ...]}}``."""
    out = [SOURCES_HEADER]
    for db, entry in data.items():
        out.append(f"\n[{db}]\n")
        for k, v in entry.items():
            if k != "files":
                out.append(f"{k} = {_toml_value(v)}\n")
        for f in entry.get("files", []):
            out.append(f"\n[[{db}.files]]\n")
            for k in FILE_KEYS:
                out.append(f"{k} = {_toml_value(f.get(k, 0 if k == 'bytes' else ''))}\n")
            for k, v in f.items():
                if k not in FILE_KEYS:
                    out.append(f"{k} = {_toml_value(v)}\n")
    return "".join(out)


def save_sources(data: dict, path: Path | None = None) -> None:
    p = path or sources_path()
    tmp = p.with_suffix(".toml.tmp")
    tmp.write_text(dump_sources(data))
    tmp.replace(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def fetch_db(db: str, accept_new_version: bool = False, sources: Path | None = None,
             today: str | None = None) -> list[FetchOutcome]:
    """Fetch every file listed for ``db``. Returns one outcome per file."""
    spath = sources or sources_path()
    data = load_sources(spath)
    if db not in data:
        raise KeyError(f"no sources listed for database {db!r}; known: {sorted(data)}")
    today = today or dt.date.today().isoformat()
    outdir = raw_dir(db)
    outcomes: list[FetchOutcome] = []
    changed = False
    for entry in data[db].get("files", []):
        dest = outdir / entry["name"]
        pinned = entry.get("sha256", "")
        if dest.exists() and pinned and sha256_file(dest) == pinned:
            outcomes.append(FetchOutcome(entry["name"], dest, "cached", dest.stat().st_size, pinned))
            continue
        if dest.exists() and pinned:
            if not accept_new_version:
                raise ChecksumMismatch(
                    f"{dest} does not match the pinned sha256 in sources.toml; delete it to re-download, "
                    "or rerun with --accept-new-version to download and pin the current upstream file")
            dest.unlink()
        if not dest.exists():
            _download(entry["url"], dest)
        digest = sha256_file(dest)
        size = dest.stat().st_size
        if pinned and digest != pinned and not accept_new_version:
            bad = dest.with_name(dest.name + ".mismatch")
            dest.replace(bad)
            raise ChecksumMismatch(
                f"{entry['url']} changed upstream: sha256 {digest} != pinned {pinned}. The download was "
                f"kept as {bad}. Rerun with --accept-new-version to pin the new file (this changes the "
                "task set version).")
        if not pinned:
            action = "recorded"
        elif digest != pinned:
            action = "accepted-new-version"
        else:
            action = "downloaded"
        if action != "downloaded":
            entry["sha256"], entry["bytes"], entry["retrieved"] = digest, size, today
            changed = True
        outcomes.append(FetchOutcome(entry["name"], dest, action, size, digest))
    if changed:
        save_sources(data, spath)
    return outcomes
