"""Command line entry point: ``duckgym <command>``."""

from __future__ import annotations

import argparse
import sys

from duckgym import paths
from duckgym.data import fetch as fetch_mod

BUILDERS = {"fec"}


def _expand(dbs: list[str], known: set[str]) -> list[str]:
    out: list[str] = []
    for item in dbs:
        for db in item.split(","):
            db = db.strip()
            if not db:
                continue
            if db == "all":
                out.extend(sorted(known))
            elif db not in known:
                raise SystemExit(f"unknown database {db!r}; known: {', '.join(sorted(known))}")
            else:
                out.append(db)
    return list(dict.fromkeys(out))


def cmd_fetch(args: argparse.Namespace) -> int:
    known = set(fetch_mod.load_sources())
    for db in _expand(args.dbs, known):
        try:
            outcomes = fetch_mod.fetch_db(db, accept_new_version=args.accept_new_version)
        except fetch_mod.ChecksumMismatch as e:
            print(f"{db}: CHECKSUM MISMATCH: {e}", file=sys.stderr)
            return 2
        for o in outcomes:
            print(f"{db}  {o.name:<22} {o.action:<20} {o.bytes:>12,d} bytes  sha256 {o.sha256[:16]}")
        if all(o.action == "cached" for o in outcomes):
            print(f"{db}: all {len(outcomes)} files present and sha256-verified, nothing downloaded")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    for db in _expand(args.dbs, BUILDERS):
        out = paths.db_file(db)
        if db == "fec":
            from duckgym.data.build_fec import build_fec

            counts = build_fec(paths.raw_dir("fec"), out)
        else:  # pragma: no cover - guarded by _expand
            raise SystemExit(f"no builder for {db}")
        for t, n in counts.items():
            print(f"{db}.{t:<8} {n:>10,d} rows")
        print(f"{db}: wrote {out} ({out.stat().st_size:,d} bytes)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from duckgym.demo import format_demo, run_demo
    from duckgym.sandbox import Profile

    states = run_demo(args.db, Profile(args.profile))
    sys.stdout.write(format_demo(states, args.observations_only))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="duckgym", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download source files into the cache (checksum-pinned)")
    f.add_argument("dbs", nargs="+", help="database names, comma lists, or 'all'")
    f.add_argument("--accept-new-version", action="store_true",
                   help="re-download and pin a file whose upstream checksum changed")
    f.set_defaults(func=cmd_fetch)
    b = sub.add_parser("build", help="build base DuckDB files from fetched sources")
    b.add_argument("dbs", nargs="+", help="database names, comma lists, or 'all'")
    b.set_defaults(func=cmd_build)
    d = sub.add_parser("demo", help="run three hand-written questions with a scripted policy")
    d.add_argument("--db", default="fec")
    d.add_argument("--profile", choices=["sealed", "naive"],
                   default="sealed")
    d.add_argument("--observations-only", action="store_true",
                   help="print only the observation texts (identical across profiles)")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
