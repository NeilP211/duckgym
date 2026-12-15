"""Command line entry point: ``duckgym <command>``."""

from __future__ import annotations

import argparse
import sys

from duckgym import paths
from duckgym.data import fetch as fetch_mod

BUILDERS = {"fec", "tlc", "fdc", "wdi", "ghcn"}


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


def _build_one(db: str, sibling: bool) -> tuple[dict[str, int], object]:
    out = paths.sibling_file(db) if sibling else paths.db_file(db)
    raw = paths.raw_dir(db)
    if db == "fec":
        from duckgym.data.build_fec import build_fec

        return build_fec(raw, out, cycle="22" if sibling else "24"), out
    if db == "tlc":
        from duckgym.data.build_tlc import build_tlc

        return build_tlc(raw, out, month="2024-02" if sibling else "2024-01"), out
    if db == "fdc":
        from duckgym.data.build_fdc import build_fdc

        return build_fdc(raw, out), out
    if db == "wdi":
        from duckgym.data.build_wdi import build_wdi

        return build_wdi(raw, out), out
    if db == "ghcn":
        from duckgym.data.build_ghcn import BASE_YEAR, SIBLING_YEAR, build_ghcn, station_cut_of

        if sibling:  # same station sample as the base year
            return build_ghcn(raw, out, year=SIBLING_YEAR, station_cut=station_cut_of(paths.db_file(db))), out
        return build_ghcn(raw, out, year=BASE_YEAR), out
    raise SystemExit(f"no builder for {db}")  # pragma: no cover - guarded by _expand


def cmd_build(args: argparse.Namespace) -> int:
    from duckgym.data.common import MAX_BYTES
    from duckgym.data.instances import SIBLING_PERIOD, sibling_raw_present

    status = 0
    for db in _expand(args.dbs, BUILDERS):
        for sibling in ([False, True] if db in SIBLING_PERIOD else [False]):
            label = f"{db} sibling ({SIBLING_PERIOD[db]})" if sibling else db
            if sibling and not sibling_raw_present(db):
                paths.sibling_file(db).unlink(missing_ok=True)
                print(f"{label}: source files missing, sibling not built; FALLBACK: instances use a third subsample")
                continue
            counts, out = _build_one(db, sibling)
            label = f"{db} sibling ({SIBLING_PERIOD[db]})" if sibling else db
            for t, n in counts.items():
                print(f"{label}.{t:<14} {n:>10,d} rows")
            size = out.stat().st_size
            print(f"{label}: wrote {out} ({size:,d} bytes)")
            if size > MAX_BYTES:
                print(f"{label}: FILE OVER THE {MAX_BYTES:,d}-BYTE CAP", file=sys.stderr)
                status = 1
    return status


def cmd_instances(args: argparse.Namespace) -> int:
    from duckgym.data.instances import build_global

    if not args.global_:
        raise SystemExit("only --global instances exist so far (task-targeted instances are built per task)")
    for db in _expand(args.db, BUILDERS):
        for spec, path, counts in build_global(db):
            rows = ", ".join(f"{t} {n:,d}" for t, n in counts.items())
            print(f"{db} {spec.name:<14} {rows}")
            print(f"{db} {spec.name:<14} -> {path} ({path.stat().st_size:,d} bytes)")
    return 0


def cmd_cards(args: argparse.Namespace) -> int:
    from duckgym.data.cards import write_cards

    out, cards = write_cards(args.out)
    for db, c in cards["databases"].items():
        rows = ", ".join(f"{t} {n:,d}" for t, n in c["base"]["rows"].items())
        print(f"{db:<5} {c['split']:<5} {c['base']['bytes']:>11,d} bytes  {rows}")
        for fb in c["fallbacks"]:
            print(f"{db:<5} FALLBACK: {fb}")
    print(f"wrote {out}")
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
    i = sub.add_parser("instances", help="build hidden-instance files from the base databases")
    i.add_argument("--global", dest="global_", action="store_true",
                   help="build the prebuilt instances: shuffle, two subsamples, sibling where defined")
    i.add_argument("--db", nargs="+", default=["all"], help="database names, comma lists, or 'all' (default)")
    i.set_defaults(func=cmd_instances)
    c = sub.add_parser("cards", help="write the data card of every database (sources, rows, roles, sampling)")
    c.add_argument("--out", default="results/data_cards.json")
    c.set_defaults(func=cmd_cards)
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
