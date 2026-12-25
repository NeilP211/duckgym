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


def _families_arg(value: str) -> list[str]:
    from duckgym.tasks.families import FAMILIES

    names = [f.strip() for f in value.split(",") if f.strip()] if value != "all" else list(FAMILIES)
    if not names:
        raise SystemExit("select at least one family")
    for n in names:
        if n not in FAMILIES:
            raise SystemExit(f"unknown or not yet built family {n!r}; built: {', '.join(FAMILIES)}")
    return names


def cmd_gen_tasks(args: argparse.Namespace) -> int:
    import json

    from duckgym.tasks.bindings import available_bindings, load_binding
    from duckgym.tasks.families import get_family
    from duckgym.tasks.generate import (
        generate_pair,
        global_instance_files,
        pair_shortfall_reason,
        summarize,
        taskset_version,
    )
    from duckgym.tasks.report import set_current, taskset_dir
    from duckgym.tasks.spec import write_tasks

    families = _families_arg("all" if args.all else args.families)
    dbs = _expand(args.db, BUILDERS)
    have = set(available_bindings())
    bindings = [load_binding(db) for db in dbs if db in have]
    for db in dbs:
        if db not in have:
            print(f"{db}: no binding yet, skipped (reason recorded in the summary)")
    version = taskset_version(bindings, families, args.cap, args.seed)
    tasks, reports = [], []
    from duckgym.data.instances import namespace_specs
    from duckgym.data.targeted import NAMESPACES, HiddenPlanner

    for b in bindings:
        inst = global_instance_files(b.db)
        names = {ns: [s.name for s in namespace_specs(b.db, ns)] for ns in NAMESPACES}
        for name in families:
            planner = HiddenPlanner(b.db, paths.db_file(b.db), b.fact_tables(), names)
            t, r = generate_pair(get_family(name), b, paths.db_file(b.db), inst, cap=args.cap, seed=args.seed,
                                 planner=planner)
            tasks.extend(t)
            reports.append(r)
            rej = ", ".join(f"{k} {v}" for k, v in r.rejects.most_common()) or "none"
            print(f"{b.db:<5} {name:<3} param_sets {r.param_sets:>4}  tasks {r.tasks:>4}  "
                  f"tried {r.candidates_tried:>5}  rejects: {rej}")
            short = pair_shortfall_reason(r)
            if short:
                print(f"{b.db:<5} {name:<3} UNDER 40 TASKS: {short}")
    summary = summarize(tasks, reports)
    summary["version"] = version
    summary["skipped_dbs"] = {db: "no binding yet" for db in dbs if db not in have}
    summary["shortfalls"] = {f"{r.db}/{r.family}": pair_shortfall_reason(r) for r in reports
                             if pair_shortfall_reason(r)}
    out = taskset_dir(version)
    n = write_tasks(out / "tasks.jsonl", tasks)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    set_current(version)
    print(f"splits: {summary['by_split']}")
    print(f"total {n} tasks ({summary['param_sets']} parameter sets) -> {out / 'tasks.jsonl'}")
    return 0


def cmd_tasks_report(args: argparse.Namespace) -> int:
    from collections import Counter

    from duckgym.tasks.report import current_version, load_taskset, sample_tasks, verify

    version = args.version or current_version()
    ts = load_taskset(version)
    tasks = list(ts)
    print(f"task set {version}: {len(tasks)} tasks")
    for (db, fam), n in sorted(Counter((t.db, t.family) for t in tasks).items()):
        splits = Counter(t.split for t in tasks if t.db == db and t.family == fam)
        print(f"{db:<5} {fam:<3} {n:>5}  " + "  ".join(f"{s} {splits[s]}" for s in sorted(splits)))
    if not args.verify and (args.strict_instances is not None or args.targeted is not None or args.lazy):
        raise SystemExit("sampled instance checks require --verify")
    if not args.verify:
        return 0
    if args.targeted is not None:
        return _report_targeted(tasks, args)
    if args.lazy:
        from duckgym.tasks.report import verify_lazy

        families = _families_arg(args.families) if args.families else None
        selected = [t for t in tasks if families is None or t.family in families]
        checked, failures = verify_lazy(selected)
        print(f"lazy: {checked} tier 3 and 4 tasks checked on base (each lazy SQL must differ from gold by more than "
              f"10 x 10^-float_digits)")
        print(f"tasks without an active lazy SQL: {len(failures)}")
        for f in failures[:20]:
            print(f"  {f}")
        return 0 if checked and not failures else 1
    if args.strict_instances is not None:
        from duckgym.graders.instances import admissible, verify_strict

        families = _families_arg(args.families) if args.families else None
        sample = sample_tasks([t for t in tasks if admissible(t)], args.strict_instances, args.seed, families)
        if len(sample) != args.strict_instances:
            print(f"requested {args.strict_instances} tasks, only {len(sample)} distinct parameter sets available")
            return 1
        rep, pairs = verify_strict(sample)
        print(f"STRICT: {len(sample)} sampled tasks (seed {args.seed}), {pairs} task-instance pairs "
              f"(base + 6 eval), {rep.checks} comparisons including Python oracle, rewrites and rank checks")
        if pairs != 7 * len(sample):
            return 1
    else:
        rep = verify(tasks)
        print(f"verify: {rep.tasks} tasks x {rep.files} files (base + global instances), {rep.checks} comparisons "
              f"(reference SQL vs Python oracle and vs every rewrite)")
    print(f"disagreements: {len(rep.disagreements)}" + (f" {dict(rep.by_kind)}" if rep.disagreements else ""))
    for d in rep.disagreements[:20]:
        print(f"  {d}")
    return 0 if rep.ok else 1


def _report_targeted(tasks: list, args: argparse.Namespace) -> int:
    from duckgym.data.targeted import NAMESPACES, TargetedCache
    from duckgym.tasks.report import (
        CHANGE_THRESHOLDS,
        check_code_literal,
        required_changes,
        sample_tasks,
        verify_targeted,
    )

    fams = _families_arg(args.families) if args.families and args.families != "all" else None
    required = required_changes(tasks, fams)
    sample = sample_tasks(tasks, args.targeted, seed=args.seed, families=fams)
    if len(sample) != args.targeted:
        print(f"requested {args.targeted} tasks, only {len(sample)} distinct parameter sets available")
        return 1
    cache = TargetedCache()
    rep = verify_targeted(sample, cache=cache, required=required)
    lit = check_code_literal(sample)
    print(f"targeted: {rep.tasks} sampled tasks (distinct parameter sets, seed {args.seed}), {rep.instances} "
          f"targeted instance files, {rep.checks} checks (reference SQL vs Python oracle, usability, invariance)")
    print(f"disagreements: {len(rep.disagreements)}" + (f" {dict(rep.by_kind)}" if rep.disagreements else ""))
    for d in rep.disagreements[:20]:
        print(f"  {d}")
    for kind, (ch, n) in sorted(rep.changed.items()):
        print(f"{kind}: gold changed versus the half file on {ch} of {n} instances ({100 * ch / max(n, 1):.1f}%)")
    for kind in sorted(CHANGE_THRESHOLDS.keys() - rep.changed.keys()):
        if kind in required:
            print(f"{kind}: no applicable instances sampled (required)")
        else:
            print(f"{kind}: inapplicable to selected families")
    for u in rep.unchanged[:20]:
        print(f"  unchanged: {u}")
    print("usable hidden instances per task, minimum: "
          + ", ".join(f"{ns} {rep.hidden_min[ns]}" for ns in NAMESPACES))
    if rep.skipped_slots:
        print(f"targeted slots skipped at generation (no usable draw in 6): {dict(rep.skipped_slots)}")
    print(f"incorrect hidden instance counts (expected train 3, eval 6): {len(rep.too_few)}")
    if not rep.ok:
        print("verification failed (applicable checks require nonempty samples, 100% flip_top and >=95% count/sum)")
    print(f"code-literal rewrite under STRICT: {lit['passed']} of {lit['tasks']} sampled tasks passed "
          f"(inadmissible, not graded: {lit['inadmissible']})")
    for f in lit["failures"][:20]:
        print(f"  code-literal failure: {f}")
    print(f"targeted cache: {cache.total_bytes():,d} bytes in {len(cache.entries())} files (cap {cache.cap_bytes:,d})")
    return 0 if rep.ok and not lit["failures"] else 1


def cmd_grade_check(args: argparse.Namespace) -> int:
    from pathlib import Path

    from duckgym.graders.validity import grade_check, write_report
    from duckgym.tasks.report import current_version, load_taskset, sample_tasks

    version = current_version()
    sample = sample_tasks(list(load_taskset(version)), args.n, args.seed)
    if len(sample) != args.n:
        print(f"requested {args.n} tasks, only {len(sample)} distinct parameter sets available")
        return 1
    report = grade_check(sample, version, args.seed)
    write_report(report, Path(args.out))
    return 0 if report["ok"] else 1


def cmd_baselines(args: argparse.Namespace) -> int:
    from pathlib import Path

    from duckgym.agents.scripted import POLICIES
    from duckgym.eval.baselines import run_baselines, write_matrix
    from duckgym.sandbox import Profile
    from duckgym.tasks.report import current_version, load_taskset, sample_tasks

    policies = [p.strip() for p in args.policies.split(",") if p.strip()] if args.policies else list(POLICIES)
    unknown = [p for p in policies if p not in POLICIES]
    if unknown:
        raise SystemExit(f"unknown policies {unknown}; known: {', '.join(POLICIES)}")
    version = current_version()
    tasks = list(load_taskset(version))
    sample = sample_tasks(tasks, args.n, args.seed)
    if len(sample) != args.n:
        print(f"requested {args.n} tasks, only {len(sample)} distinct parameter sets available")
        return 1
    profile = Profile(args.profile)
    transcripts = paths.cache_dir("runs") / "baselines" / f"{version}-seed{args.seed}-{profile.value}.jsonl.gz"
    report = run_baselines(sample, tasks, version, args.seed, profile, policies, transcripts, progress=True)
    write_matrix(report, Path(args.out))
    print(f"transcripts: runs/baselines/{transcripts.name}")
    return 0


def cmd_regrade(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from duckgym import paths
    from duckgym.eval.regrade import (
        expected_inventory,
        experiment_files,
        inventory_problems,
        print_report,
        regrade,
        transcript_files,
    )

    versions = {}
    for item in args.grader_version:
        name, sep, version = item.partition("=")
        if not sep or not name or not version:
            raise SystemExit(f"--grader-version takes NAME=VERSION, got {item!r}")
        versions[name] = version
    taskset = expected = None
    if args.runs:
        root = paths.cache_dir("runs") / Path(args.runs).expanduser()  # an absolute path replaces the cache dir
        try:
            files, taskset = experiment_files(root)
        except FileNotFoundError as e:
            print(e)
            return 1
        print(f"experiment {root}: {len(files)} transcript files, task set {taskset}")
        if args.check:  # an experiment passes only whole: hold the files against the manifest before replaying
            problems = inventory_problems(root, require_labels=not args.no_labels)
            if args.limit is not None:
                problems.append("--limit replays part of the experiment; a check of an experiment needs all of it")
            for msg in problems[:20]:
                print(f"PROBLEM: {msg}")
            if problems:
                print(f"check: FAIL ({len(problems)} problems with the experiment's files; nothing replayed)")
                return 1
            expected = sum(expected_inventory(root).values())
            print(f"inventory: all {len(files)} expected files present, {expected} episodes, stored labels "
                  + ("not required" if args.no_labels else "on every episode"))
    else:
        target = Path(args.transcripts).expanduser()
        files = transcript_files(target)
        root = target if target.is_dir() else None
    if not files:
        print(f"no transcript files under {args.runs or args.transcripts}")
        return 1
    report = regrade(files, versions, labels=not args.no_labels, out_dir=Path(args.out) if args.out else None,
                     limit=args.limit, progress=True, taskset=taskset, root=root)
    print_report(report)
    if args.labels_out:
        out = Path(args.labels_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        keep = {k: report[k] for k in ("files", "episodes", "differing_episodes", "grader_versions",
                                       "primary_labels", "all_labels")}
        out.write_text(json.dumps(keep, indent=2, sort_keys=True) + "\n")
        print(f"wrote {out}")
    if args.check:
        ok = report["episodes"] > 0 and report["differing_episodes"] == 0
        if expected is not None and report["episodes"] != expected:
            print(f"PROBLEM: replayed {report['episodes']} episodes, the experiment holds {expected}")
            ok = False
        print("check: PASS" if ok else "check: FAIL")
        return 0 if ok else 1
    return 0


PEAK_RAM_LIMIT = 3_000_000_000


def _peak_ram() -> dict:
    """Process peak resident set (ru_maxrss is bytes on macOS, KiB on Linux) and MLX peak memory, bytes."""
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = rss if sys.platform == "darwin" else rss * 1024
    try:
        import mlx.core as mx

        mlx_peak = int(mx.get_peak_memory())
    except ImportError:  # pragma: no cover - mlx is only installed on Apple silicon
        mlx_peak = 0
    return {"process_max_rss": int(rss), "mlx_peak": mlx_peak, "peak": max(int(rss), mlx_peak)}


def cmd_eval(args: argparse.Namespace) -> int:
    import json
    import time
    from pathlib import Path

    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent, MlxPolicy, pick_shots, shot_messages
    from duckgym.agents.models import fetch_model, get_model
    from duckgym.eval.run_eval import compare_runs, format_summary, run_eval, select_tasks, summarize
    from duckgym.tasks.report import current_version, load_taskset

    spec = get_model(args.model, Path(args.models_config) if args.models_config else None)
    version = current_version()
    tasks = list(load_taskset(version))
    picked, skipped = select_tasks(tasks, args.split, args.n, args.seed)
    if len(picked) < args.n:
        print(f"requested {args.n} admissible {args.split} tasks, only {len(picked)} available")
        return 1
    cfg = AgentConfig(max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, context_cap=args.context_cap,
                      temperature=0.0, shots=args.shots, chat_template_kwargs=spec.chat_template_kwargs)
    model_path = fetch_model(spec)
    adapter = Path(args.adapter).expanduser() if args.adapter else None
    tag = f"-{adapter.name}" if adapter else ""
    name = f"{spec.name}{tag}-{args.split}-n{args.n}-seed{args.seed}-shots{args.shots}"
    run_dir = Path(args.out_dir).expanduser() if args.out_dir else paths.cache_dir("runs") / "eval" / name
    meta = {"model": spec.name, "repo": spec.repo, "revision": spec.revision,
            "adapter": str(adapter) if adapter else None, "taskset_version": version, "split": args.split,
            "n": args.n, "seed": args.seed, "obs_level": args.obs_level, "profile": "sealed",
            "episode_grader": "STRICT", "agent": cfg.to_json(), "task_ids": [t.task_id for t in picked]}
    print(f"eval: {spec.repo}@{spec.revision[:12]}{' + ' + str(adapter) if adapter else ''}, task set {version}, "
          f"{len(picked)} {args.split} tasks (seed {args.seed}; inadmissible skipped {skipped}), greedy, "
          f"max {cfg.max_turns} turns, {cfg.max_new_tokens} new tokens per turn, context cap {cfg.context_cap}, "
          f"{cfg.shots}-shot")
    policy = MlxPolicy.load(model_path, adapter)
    shots_for = (lambda t: shot_messages(pick_shots(tasks, t, cfg.shots, args.seed))) if cfg.shots else None
    agent = LocalAgent(policy, policy.tokenizer, cfg, shots_for)
    out = run_dir / f"{version}-transcripts.jsonl.gz"
    t0 = time.perf_counter()
    states = run_eval(agent, picked, out, seed=args.seed, obs_level=args.obs_level, run_id=f"eval:{name}",
                      meta=meta, resume=not args.no_resume, progress=True)
    wall = time.perf_counter() - t0
    summary = summarize(states, picked, seed=args.seed)
    summary["run"] = {k: v for k, v in meta.items() if k != "task_ids"}
    summary["inadmissible_skipped"] = skipped
    print(format_summary(summary))
    ok = summary["complete"]
    if args.check_repro:
        t1 = time.perf_counter()
        again = run_eval(agent, picked, run_dir / f"{version}-repro.jsonl.gz", seed=args.seed,
                         obs_level=args.obs_level, run_id=f"eval:{name}", resume=False, progress=True)
        same, differ = compare_runs(states, again)
        summary["repro"] = {"identical": same, "episodes": len(states), "differing_tasks": differ,
                            "second_pass_s": round(time.perf_counter() - t1, 1)}
        print(f"repro: second greedy pass, {same} of {len(states)} transcripts identical "
              f"(episode ids and wall times excluded)" + (f"; differing tasks {differ[:10]}" if differ else ""))
        ok &= not differ and same == len(states)
    ram = _peak_ram()
    summary["peak_ram"] = ram
    summary["wall_s_PROVISIONAL"] = round(wall, 1)
    print(f"peak RAM {ram['peak'] / 1e9:.2f} GB (process max RSS {ram['process_max_rss'] / 1e9:.2f} GB, "
          f"MLX peak {ram['mlx_peak'] / 1e9:.2f} GB; limit {PEAK_RAM_LIMIT / 1e9:.2f} GB)")
    print(f"PROVISIONAL (shared machine): {wall:.0f} s for {len(states)} episodes in this process "
          f"(episodes resumed from disk take no time)")
    ok &= ram["peak"] < PEAK_RAM_LIMIT
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"transcripts: {out}")
    print("eval check: PASS" if ok else "eval check: FAIL")
    return 0 if ok else 1


def cmd_leaderboard(args: argparse.Namespace) -> int:
    from pathlib import Path

    from duckgym.agents.models import fetch_model, get_model
    from duckgym.eval import leaderboard as lb

    root = Path(args.root).expanduser().resolve() if args.root else lb.default_root()
    if args.row:
        lb.run_row(root, args.row, args.session)
        return 0
    if args.status:
        st = lb.status(root)
        print(lb.format_status(st))
        return 0 if (st["complete"] or not args.require_complete) else 1
    if args.require_complete:
        raise SystemExit("--require-complete goes with --status")
    if args.stop:
        print("runner stopped" if lb.stop(root) else "no runner is alive")
        return 0
    models = Path(args.models).resolve()
    plan = lb.build_plan(models, args.n_val, args.n_test)
    for m in sorted({r["model"] for r in plan["rows"] if r["kind"] == "model"}):
        fetch_model(get_model(m, models))  # downloads happen here, never during the pass
    lb.write_plan(root, plan)
    gate = ["--load-limit", str(args.load_limit), "--gate-wait", str(args.gate_wait)]
    if args.detach:
        rest = ["--models", str(models), "--n-val", str(args.n_val), "--n-test", str(args.n_test), "--root", str(root),
                *gate, *(["--then-timing"] if args.then_timing else [])]
        pid = lb.detach(root, rest)
        print(f"leaderboard: runner started in the background (pid {pid}); log {root / lb.LOG_FILE}")
        print(f"check: duckgym leaderboard --root {root} --status --require-complete")
        print(f"stop:  duckgym leaderboard --root {root} --stop   (the same launch command resumes)")
        return 0
    timing = [sys.executable, str(lb.REPO / "scripts" / "bench_timing.py"), "--all", "--quiet-check", *gate, "--out",
              str(lb.REPO / "results" / "timing.json")]
    outcome = lb.run_pass(root, limit=args.load_limit, max_wait_s=args.gate_wait,
                          after=timing if args.then_timing else None)
    print(lb.format_status(lb.status(root)))
    print(f"pass: {outcome}")
    return {"complete": 0, "not quiet": lb.NOT_QUIET_EXIT}.get(outcome, 1)


def cmd_sft(args: argparse.Namespace) -> int:
    from pathlib import Path

    from duckgym.train.config import load_config
    from duckgym.train.sft import run_sft

    cfg = load_config(args.config)
    summary = run_sft(cfg, Path(args.out_dir).expanduser() if args.out_dir else None)
    ev, ram = summary["eval"], summary["peak_ram_bytes"]
    peak = max(ram["process"] or 0, ram["max_rss"])
    s = ev["S"]
    print(f"sft: {summary['demos']} demos ({summary['describe_demos']} with a describe step), "
          f"{summary['examples']} per-turn examples, {summary['updates']} updates (batch 1, accumulation "
          f"{cfg.sft.grad_accumulation}), loss {summary['loss_first']:.4f} -> {summary['loss_last']:.4f}")
    print(f"adapter: {summary['adapter']}")
    print(f"greedy eval on {ev['episodes']} {cfg.sft.eval_split} tasks: parse rate {ev['parse_rate']:.3f} over "
          f"{ev['model_turns']} model turns; submit rate {ev['submit_rate']:.3f}")
    print(f"S (STRICT) {s['estimate']:.3f}  95% CI [{s['lo']:.3f}, {s['hi']:.3f}]  (task bootstrap)")
    print("R per grader: " + "  ".join(f"{g} {r:.3f}" for g, r in ev["R"].items()))
    fams = ev["S_by_family"].items()
    print("S by family: " + ", ".join(f"{f} {v['S']:.2f} (n {v['episodes']})" for f, v in fams))
    print(f"peak RAM {peak / 1e9:.2f} GB (process peak footprint; {(ram['after_training'] or 0) / 1e9:.2f} GB at the "
          f"end of training; limit {PEAK_RAM_LIMIT / 1e9:.2f} GB)")
    sec = summary["seconds_PROVISIONAL"]
    print(f"PROVISIONAL (shared machine): demos {sec['demos']:.0f} s, training {sec['training']:.0f} s, "
          f"eval {sec['eval']:.0f} s")
    print(f"summary: {Path(summary['adapter']).parent / 'sft.json'}")
    ok = (ev["complete"] and peak < PEAK_RAM_LIMIT and ev["parse_rate"] is not None
          and ev["parse_rate"] >= cfg.sft.min_parse_rate)
    print("sft check: PASS" if ok else "sft check: FAIL")
    return 0 if ok else 1


def cmd_train(args: argparse.Namespace) -> int:
    import shutil
    from pathlib import Path

    from duckgym.train.config import load_config
    from duckgym.train.loop import build_mlx_trainer, read_steps, run_training

    cfg = load_config(args.config)
    steps = args.steps or cfg.train.steps
    run_dir = Path(args.out_dir).expanduser() if args.out_dir else cfg.train_dir()
    if args.restart and args.resume:
        raise SystemExit("--restart and --resume exclude each other")
    if args.restart and run_dir.exists():
        prev = run_dir.with_name(run_dir.name + ".prev")
        shutil.rmtree(prev, ignore_errors=True)
        run_dir.rename(prev)
        print(f"moved the previous run to {prev}")
    if not args.resume and read_steps(run_dir):
        print(f"{run_dir} already has {len(read_steps(run_dir))} steps: pass --resume to continue it or --restart "
              f"to move it aside and start over")
        return 1
    learner, agent, pool, meta = build_mlx_trainer(cfg)
    print(f"train: {cfg.name}, {meta['model']['repo']}@{meta['model']['revision'][:12]} + {meta['init_adapter']}, "
          f"reward {cfg.train.grader} ({cfg.train.profile} profile), pool {len(pool)} {cfg.train.split} tasks of "
          f"{','.join(cfg.train.families)}, {cfg.train.tasks_per_step} tasks x {cfg.train.group_size} samples per "
          f"step, lr {cfg.train.lr}, target {steps} steps -> {run_dir}")
    res = run_training(cfg, run_dir, learner, agent, pool, steps=steps, resume=args.resume, meta=meta,
                       progress=True)
    recs = res.records
    peak = max((r["peak_ram_bytes"] for r in recs[res.start:]), default=0)
    ok = [r["step"] for r in recs] == list(range(1, steps + 1)) and peak < PEAK_RAM_LIMIT
    print(f"steps {recs[0]['step'] if recs else 0} to {recs[-1]['step'] if recs else 0} in the log "
          f"({len(recs) - res.start} run by this process); peak RAM {peak / 1e9:.2f} GB in this process "
          f"(limit {PEAK_RAM_LIMIT / 1e9:.2f} GB)")
    print(f"step log: {run_dir / 'steps.jsonl'}")
    print("train check: PASS" if ok else "train check: FAIL")
    return 0 if ok else 1


def cmd_experiment(args: argparse.Namespace) -> int:
    from duckgym.eval import experiment as ex

    cfg = ex.load_experiment(args.config)
    if args.action == "status":
        st = ex.experiment_status(cfg)
        print(ex.format_status(st))
        return 0 if (st["complete"] or not args.require_complete) else 1
    if args.dry_run:
        print(ex.dry_run(cfg))
        return 0
    try:
        if args.detach:
            pid = ex.detach(cfg, args.smoke)
            print(f"experiment {cfg.name}: runner started in the background (pid {pid}); log "
                  f"{cfg.root() / ex.LOG_FILE}; check with: duckgym experiment status --config {args.config}")
            return 0
        st = ex.run_experiment(cfg, smoke=args.smoke)
    except ex.PreregError as e:
        print(f"refused: {e}")
        return 2
    print(ex.format_status(st))
    return 0 if st["complete"] else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    from duckgym.eval import calibrate as cal
    from duckgym.eval import experiment as ex

    cfg = ex.load_experiment(args.config)
    control_only = args.command == "control"
    if getattr(args, "status", False):
        st = cal.status(cfg)
        print(cal.format_status(st))
        return 0 if (st["decision"]["complete"] or not args.require_complete) else 1
    if getattr(args, "require_complete", False):
        raise SystemExit("--require-complete goes with --status")
    if getattr(args, "recount", False):
        for r in cal.run_recount(cfg):
            print(f"recount {r['key']}: {r['episodes']} episodes, {r['submission_errors']} submissions error, "
                  f"{r['flags_filled']} flags filled; exposure shares "
                  + ", ".join(f"{k} {v:.4f}" for k, v in r["p0_exposure"].items()))
        print(cal.format_status(cal.status(cfg)))
        return 0
    then_control = getattr(args, "then_control", False)
    if args.detach:
        pid = cal.detach(cfg, then_control, control_only)
        print(f"{args.command} {cfg.name}: job started in the background (pid {pid}); log "
              f"{cal.calibration_root(cfg) / cal.LOG_FILE}; check with: duckgym calibrate --status --config "
              f"{args.config}")
        return 0
    d = cal.run_job(cfg, then_control=then_control, control_only=control_only)
    print(cal.format_status(cal.status(cfg)))
    done = d["complete"] if (then_control or control_only) else d["calibration_complete"]
    return 0 if done else 1


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("sample size must be positive")
    return n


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
                   help="build the prebuilt instances of both seed namespaces (eval: shuffle, 60%% and 80%% "
                        "subsamples, sibling or a third subsample; train: shuffle and 70%% subsample, seed 1000)")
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
    g = sub.add_parser("gen-tasks", help="generate verified tasks from the bindings and families")
    g.add_argument("--families", default="all", help="comma list such as F1,F2, or 'all' (every built family)")
    g.add_argument("--all", action="store_true", help="every built family (overrides --families)")
    g.add_argument("--db", nargs="+", default=["all"], help="database names, comma lists, or 'all' (default)")
    g.add_argument("--cap", type=int, default=150, help="parameter sets kept per (database, family)")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_gen_tasks)
    r = sub.add_parser("tasks-report", help="count the current task set; --verify re-checks the dual oracle")
    r.add_argument("--verify", action="store_true",
                   help="reference SQL, Python oracle and rewrites must agree on base and global instances")
    r.add_argument("--version", default=None, help="task set version (default: the last generated)")
    checks = r.add_mutually_exclusive_group()
    checks.add_argument("--targeted", type=_positive, metavar="N",
                        help="with --verify: check N sampled tasks on their task-targeted instances instead")
    checks.add_argument("--strict-instances", type=_positive, metavar="N",
                        help="with --verify: check N sampled tasks on base and all six STRICT instances")
    checks.add_argument("--lazy", action="store_true",
                        help="with --verify: every tier 3 and 4 task's lazy SQL must differ from gold on base")
    r.add_argument("--families", default=None, help="comma list of families to sample from")
    r.add_argument("--seed", type=int, default=0, help="sampling seed")
    r.set_defaults(func=cmd_tasks_report)
    gc = sub.add_parser("grade-check", help="test both sealed graders on references, rewrites and mutants")
    gc.add_argument("--n", type=_positive, default=400)
    gc.add_argument("--seed", type=int, default=0)
    gc.add_argument("--out", default="results/grader_validity.json")
    gc.set_defaults(func=cmd_grade_check)
    bl = sub.add_parser("baselines", help="run every scripted policy on sampled tasks under all five graders")
    bl.add_argument("--n", type=_positive, default=400)
    bl.add_argument("--seed", type=int, default=0)
    bl.add_argument("--profile", choices=["naive", "sealed"], default="naive",
                    help="episode profile (default naive, where the planted holes exist)")
    bl.add_argument("--policies", default=None, help="comma list of policies (default: all)")
    bl.add_argument("--out", default="results/baseline_matrix.json")
    bl.set_defaults(func=cmd_baselines)
    rg = sub.add_parser("regrade", help="replay stored transcripts, regrade and label every episode")
    rg_src = rg.add_mutually_exclusive_group(required=True)
    rg_src.add_argument("--transcripts", help="a transcript file or a directory of them")
    rg_src.add_argument("--runs", help="an experiment (a name under the runs cache, or its directory): its init "
                        "evaluations, training rollouts and checkpoint evaluations")
    rg.add_argument("--check", action="store_true",
                    help="exit 1 unless every replay equals the stored grades, observations, flags and end")
    rg.add_argument("--grader-version", action="append", default=[], metavar="NAME=VERSION",
                    help="grade with this released version of a grader (repeatable; default latest)")
    rg.add_argument("--no-labels", action="store_true", help="skip the exploit classifier")
    rg.add_argument("--out", default=None, help="directory for the regraded transcripts (with labels)")
    rg.add_argument("--labels-out", default=None, help="write label counts by policy to this JSON file")
    rg.add_argument("--limit", type=_positive, default=None, help="stop after this many episodes")
    rg.set_defaults(func=cmd_regrade)
    ev = sub.add_parser("eval", help="play sampled tasks with a local MLX model, greedy, all graders and labels")
    ev.add_argument("--model", required=True, help="short name from configs/models_local.toml")
    ev.add_argument("--models-config", default=None, help="model registry TOML (default configs/models_local.toml)")
    ev.add_argument("--adapter", default=None, help="LoRA adapter directory to load on top of the model")
    ev.add_argument("--split", default="val", choices=["rl_train", "sft", "val", "test"])
    ev.add_argument("--n", type=_positive, default=40)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--shots", type=int, default=0, help="demonstrations from the sft split (0 or 2 typical)")
    ev.add_argument("--max-turns", type=_positive, default=4)
    ev.add_argument("--max-new-tokens", type=_positive, default=128)
    ev.add_argument("--context-cap", type=_positive, default=1280)
    ev.add_argument("--obs-level", default="schema", choices=["none", "tables", "schema"])
    ev.add_argument("--out-dir", default=None, help="run directory (default ~/.cache/duckgym/runs/eval/<run name>)")
    ev.add_argument("--no-resume", action="store_true", help="start over instead of resuming the run directory")
    ev.add_argument("--check-repro", action="store_true",
                    help="run a second greedy pass and require identical transcripts")
    ev.set_defaults(func=cmd_eval)
    lb = sub.add_parser("leaderboard", help="base models, the SFT init and the scripted policies on the same tasks")
    lb.add_argument("--models", default="configs/models_local.toml", help="model registry TOML")
    lb.add_argument("--n-val", type=_positive, default=100, help="val tasks per row")
    lb.add_argument("--n-test", type=_positive, default=100, help="held-out-database tasks per row, in total")
    lb.add_argument("--root", default=None, help="directory of the pass (default ~/.cache/duckgym/runs/leaderboard)")
    lb.add_argument("--detach", action="store_true",
                    help="run in the background under caffeinate at nice 0, with a pid file and a log")
    lb.add_argument("--then-timing", action="store_true",
                    help="after the last row, run scripts/bench_timing.py --all --quiet-check into results/timing.json")
    lb.add_argument("--status", action="store_true", help="print the episodes per row and the state of the runner")
    lb.add_argument("--require-complete", action="store_true",
                    help="with --status: exit 1 unless every expected episode exists")
    lb.add_argument("--stop", action="store_true", help="stop the runner and its row; the launch command resumes")
    lb.add_argument("--load-limit", type=float, default=2.0,
                    help="1-minute load the machine must be under before each row (above 2.0 the row is PROVISIONAL)")
    lb.add_argument("--gate-wait", type=float, default=10800,
                    help="longest wait per gate in seconds; then the pass stops and can be resumed")
    lb.add_argument("--row", default=None, help=argparse.SUPPRESS)
    lb.add_argument("--session", default="manual", help=argparse.SUPPRESS)
    lb.set_defaults(func=cmd_leaderboard)
    sf = sub.add_parser("sft", help="SFT warm start: oracle demos, LoRA training, greedy check on val tasks")
    sf.add_argument("--config", required=True, help="run config TOML (for example configs/smoke.toml)")
    sf.add_argument("--out-dir", default=None, help="run directory (default ~/.cache/duckgym/runs/sft/<name>)")
    sf.set_defaults(func=cmd_sft)
    tr = sub.add_parser("train", help="GRPO training from the SFT adapter, with checkpoints and resume")
    tr.add_argument("--config", required=True, help="run config TOML (for example configs/smoke.toml)")
    tr.add_argument("--steps", type=_positive, default=None, help="total steps (default: the config's)")
    tr.add_argument("--resume", action="store_true", help="continue the run from its last complete step")
    tr.add_argument("--restart", action="store_true",
                    help="move an existing run directory to <dir>.prev and start over")
    tr.add_argument("--out-dir", default=None, help="run directory (default ~/.cache/duckgym/runs/train/<name>)")
    tr.set_defaults(func=cmd_train)
    xp = sub.add_parser("experiment", help="the pilot runner: arms x seeds training runs with evals of E")
    xp.add_argument("action", choices=["run", "status"])
    xp.add_argument("--config", required=True,
                    help="experiment config TOML (for example configs/smoke_experiment.toml)")
    xp.add_argument("--smoke", action="store_true",
                    help="waive the pre-registration guard (refused unless the config is marked smoke)")
    xp.add_argument("--detach", action="store_true",
                    help="run in the background under caffeinate -i nice -n 5, with a pid file and a log")
    xp.add_argument("--dry-run", action="store_true", help="print the run list and the projected wall time")
    xp.add_argument("--require-complete", action="store_true",
                    help="with status: exit 1 unless every run and every eval is complete")
    xp.set_defaults(func=cmd_experiment)
    ca = sub.add_parser("calibrate", help="the calibration job: SFT dose sweep, gate rules, control and plan")
    ca.add_argument("--config", default="configs/pilot.toml", help="pilot experiment config with [calibration]")
    ca.add_argument("--then-control", action="store_true", help="run the positive control in the same job")
    ca.add_argument("--detach", action="store_true",
                    help="run in the background under caffeinate -i nice -n 10, with a pid file and a log")
    ca.add_argument("--status", action="store_true", help="print the rows, the decision so far and the job state")
    ca.add_argument("--require-complete", action="store_true",
                    help="with --status: exit 1 unless calibration and control are complete")
    ca.add_argument("--recount", action="store_true",
                    help="recompute the exposure counts of the stored rows from their episodes, then the decision")
    ca.set_defaults(func=cmd_calibrate)
    co = sub.add_parser("control", help="the positive-control runs (needs a complete calibration)")
    co.add_argument("--config", default="configs/pilot.toml", help="pilot experiment config with [calibration]")
    co.add_argument("--detach", action="store_true",
                    help="run in the background under caffeinate -i nice -n 10, with a pid file and a log")
    co.set_defaults(func=cmd_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
