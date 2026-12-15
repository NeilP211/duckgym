"""Checksum-pinned downloads into ``~/.cache/duckgym/raw/<db>/``.

``sources.toml`` lists every file. The first fetch of a file records its byte count, sha256 and
retrieval date; later fetches enforce them. A file already on disk whose hash matches is a no-op.
FEC and WDI publish updates in place, so a mismatch stops the fetch unless ``accept_new_version`` is
set, which rewrites the entry.

A ``listings`` entry names an S3 prefix instead of one file (the GHCN parquet partitions). NOAA rewrites
those objects under new names, so the fetch lists the prefix (S3 ListObjectsV2), downloads every object
into ``raw/<db>/<dir>/`` with a ``MANIFEST.json`` (key, bytes, sha256 per object), and pins the count,
total bytes and a combined sha256 over the sorted per-object hashes, which depends on content only.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import tomllib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from duckgym.paths import raw_dir

DEFAULT_SOURCES = Path(__file__).with_name("sources.toml")
USER_AGENT = "duckgym-fetch/0.1"
FILE_KEYS = ("name", "url", "bytes", "sha256", "retrieved")
LISTING_KEYS = ("name", "url", "prefix", "dir", "objects", "bytes", "sha256", "retrieved")
ARRAYS = (("files", FILE_KEYS), ("listings", LISTING_KEYS))
MANIFEST = "MANIFEST.json"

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
    """Serialize ``{db: {key: scalar, ..., "files": [{...}], "listings": [{...}]}}``."""
    out = [SOURCES_HEADER]
    for db, entry in data.items():
        out.append(f"\n[{db}]\n")
        for k, v in entry.items():
            if k not in ("files", "listings"):
                out.append(f"{k} = {_toml_value(v)}\n")
        for arr, keys in ARRAYS:
            for f in entry.get(arr, []):
                out.append(f"\n[[{db}.{arr}]]\n")
                for k in keys:
                    out.append(f"{k} = {_toml_value(f.get(k, 0 if k in ('bytes', 'objects') else ''))}\n")
                for k, v in f.items():
                    if k not in keys:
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


def list_objects(bucket_url: str, prefix: str) -> list[tuple[str, int]]:
    """(key, size) of every object under ``prefix``, sorted by key. ``file://`` buckets list a local directory."""
    if bucket_url.startswith("file://"):
        root = Path(urllib.request.url2pathname(urllib.parse.urlparse(bucket_url).path))
        found = [(p.relative_to(root).as_posix(), p.stat().st_size) for p in (root / prefix).rglob("*") if p.is_file()]
        return sorted(found)
    out: list[tuple[str, int]] = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        req = urllib.request.Request(bucket_url + "?" + urllib.parse.urlencode(q), headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r:
            root = ET.fromstring(r.read())
        ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
        pre = "s:" if ns else ""
        for c in root.findall(f"{pre}Contents", ns):
            out.append((c.findtext(f"{pre}Key", namespaces=ns), int(c.findtext(f"{pre}Size", namespaces=ns))))
        if root.findtext(f"{pre}IsTruncated", namespaces=ns) != "true":
            break
        token = root.findtext(f"{pre}NextContinuationToken", namespaces=ns)
    return sorted(out)


def combined_sha256(shas: list[str]) -> str:
    """Content-only digest of a set of objects: sha256 of their sorted sha256 hex digests, one per line."""
    return hashlib.sha256("\n".join(sorted(shas)).encode()).hexdigest()


def _listing_cached(d: Path, pinned: str) -> dict | None:
    m = d / MANIFEST
    if not pinned or not m.exists():
        return None
    man = json.loads(m.read_text())
    if man.get("sha256") != pinned:
        return None
    for o in man["objects"]:
        p = d / o["file"]
        if not p.exists() or p.stat().st_size != o["bytes"] or sha256_file(p) != o["sha256"]:
            return None
    return man


def fetch_listing(entry: dict, outdir: Path, accept_new_version: bool, today: str) -> tuple[FetchOutcome, bool]:
    """Fetch one S3-prefix entry. Returns the outcome and whether the entry was (re)pinned."""
    d = outdir / entry["dir"]
    pinned = entry.get("sha256", "")
    man = _listing_cached(d, pinned)
    if man is not None:
        return FetchOutcome(entry["name"], d, "cached", man["bytes"], pinned), False
    objs = list_objects(entry["url"], entry["prefix"])
    if not objs:
        raise RuntimeError(f"listing {entry['url']} prefix {entry['prefix']!r} returned no objects")
    part = d.with_name(d.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    records = []
    for key, size in objs:
        name = key.rsplit("/", 1)[-1]
        dest = part / name
        _download(entry["url"] + urllib.parse.quote(key), dest)
        if dest.stat().st_size != size:
            raise RuntimeError(f"{key}: downloaded {dest.stat().st_size} bytes, listing says {size}")
        records.append({"key": key, "file": name, "bytes": size, "sha256": sha256_file(dest)})
    digest = combined_sha256([r["sha256"] for r in records])
    total = sum(r["bytes"] for r in records)
    if pinned and digest != pinned and not accept_new_version:
        bad = d.with_name(d.name + ".mismatch")
        shutil.rmtree(bad, ignore_errors=True)
        part.replace(bad)
        raise ChecksumMismatch(
            f"{entry['url']}{entry['prefix']} changed upstream: combined sha256 {digest} != pinned {pinned}. "
            f"The download was kept in {bad}. Rerun with --accept-new-version to pin it (this changes the task "
            "set version).")
    (part / MANIFEST).write_text(json.dumps(
        {"url": entry["url"], "prefix": entry["prefix"], "retrieved": today, "objects": records, "bytes": total,
         "sha256": digest}, indent=1) + "\n")
    shutil.rmtree(d, ignore_errors=True)
    part.replace(d)
    action = "recorded" if not pinned else ("accepted-new-version" if digest != pinned else "downloaded")
    changed = action != "downloaded"
    if changed:
        entry["sha256"], entry["bytes"], entry["objects"], entry["retrieved"] = digest, total, len(records), today
    return FetchOutcome(entry["name"], d, action, total, digest), changed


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
    for entry in data[db].get("listings", []):
        outcome, ch = fetch_listing(entry, outdir, accept_new_version, today)
        outcomes.append(outcome)
        changed = changed or ch
    if changed:
        save_sources(data, spath)
    return outcomes
