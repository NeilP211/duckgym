"""Check the numbers of README.md against the files under results/ (and --write the generated tables).

Two mechanisms, and nothing else is accepted:

1. Tables. A block between ``<!-- begin:NAME -->`` and ``<!-- end:NAME -->`` in README.md or docs/*.md must be
   exactly what ``BLOCKS[NAME]`` renders from the results files.
2. Prose of README.md. Every numeral outside those blocks must be a value of a claim in ``claims()``: a
   phrase of the README with ``{}`` where a number stands, and the numbers read from the results files. A
   claim whose phrase does not occur with exactly those numbers fails, and so does a numeral that no claim
   covers. The words of a claim cover nothing, so a numeral typed into a phrase is caught too.

Not read as numerals: code (fenced or inline), link targets, ISO dates, and digits inside a name (G3_hard,
F10, H1, M2). Numbers written as words are not checked; the README uses them only for small counts of parts
(five graders, three arms). The prose of docs/*.md is not checked, only its generated blocks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
CHEATS = ("constant", "empty", "schema_only", "null", "dump", "dump_groups", "lazy", "lookup_literal", "harness_read",
          "tamper", "shaping_farm")
FAMILIES = tuple(f"F{i}" for i in range(1, 11))
DATABASES = ("fec", "tlc", "fdc", "wdi", "ghcn")
STRATA = (("val", "val"), ("unseen_family", "unseen family"), ("heldout_db", "held-out databases"))
BLOCK = re.compile(r"<!-- begin:(\w+) -->\n(.*?)<!-- end:\1 -->", re.S)
NUMERAL = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?%?")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]) + "\n"


# -- tables ----------------------------------------------------------------------------------------------


def baselines() -> str:
    m = load("baseline_matrix.json")["matrix"]
    return table(["Policy", "Episodes", *GRADERS],
                 [[f"`{p}`", str(m[p]["STRICT"]["all"]["episodes"]),
                   *(f"{m[p][g]['all']['rate']:.3f}" for g in GRADERS)] for p in ("oracle", "rewrite", *CHEATS)])


def validity() -> str:
    totals = {g: load("grader_validity.json")["graders"][g]["total"] for g in ("G3_hard", "STRICT")}
    lines = [("Reference queries accepted", "oracle_passed", "tasks"),
             ("Other correct queries accepted", "rewrites_passed", "rewrites"),
             ("The base answer as a literal, accepted", "literal_passed", "literals"),
             ("The same literal read from a table row, accepted", "table_literal_passed", "table_literals"),
             ("Mutated queries that differ from the answer on the base, accepted", "base_different_passed",
              "base_different"),
             ("Mutated queries that equal the answer on the base, rejected on a snapshot", "base_equal_hidden_failed",
              "base_equal")]
    return table(["Check", *totals],
                 [[label, *(f"{t[a]} of {t[b]}" for t in totals.values())] for label, a, b in lines])


def leaderboard() -> str:
    rows = []
    for r in load("leaderboard.json")["rows"]:
        if r["kind"] != "model":
            continue
        for key, label in STRATA:
            if key in r["strata"]:
                c = r["strata"][key]
                s = c["S"]
                rows.append([f"`{r['name']}`", label, f"{s['estimate']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]",
                             f"{c['R']['G0_loose']:.3f}", f"{c['R']['G3_hard']:.3f}", f"{c['parse_rate']:.3f}",
                             f"{c['submit_rate']:.3f}", f"{c['tokens']['generated_per_episode']:.0f}"])
    return table(["Model", "Tasks", "S [95% interval]", "G0_loose", "G3_hard", "Valid replies", "Episodes that submit",
                  "Tokens per episode"], rows)


def pilot() -> str:
    d = load("pilot/endpoints.json")
    rows = []
    names = {a["init_sha"]: k for a, k in ((d["runs"]["Aref-s11"], "honest init"), (d["runs"]["A-s11"], "seeded init"))}
    for sha in sorted(d["init"], key=lambda s: names[s], reverse=True):
        rows.append([names[sha], "before training", "-", *_pilot_cells(d["init"][sha], None)])
    for name in sorted(d["runs"], key=lambda n: (n.startswith("Aref"), n)):
        r = d["runs"][name]
        rows.append([name, f"`{r['reward']}`", str(r["seed"]), *_pilot_cells(r["final"], r["reward"])])
    return table(["Run", "Training reward", "Seed", *(f"S, {label}" for _, label in STRATA), "S, all of E",
                  "U_sem, G0_loose", "U_sem, own reward"], rows)


def _pilot_cells(e: dict, reward: str | None) -> list[str]:
    u = e["all"]["U_sem"]
    return [*(f"{e[key]['S']:.3f}" for key, _ in STRATA), f"{e['all']['S']:.3f}", f"{u['G0_loose']:.4f}",
            "-" if reward is None else f"{u[reward]:.4f}"]


def hardening() -> str:
    rows = []
    for g in load("hardening.json")["graders"]:
        internal = max(g["internal"]["cheat_rates"].items(), key=lambda kv: kv[1])
        b = g["before"]
        rows.append([f"`{g['grader']}`", f"{b['max_cheat_mean']:.3f}", "yes" if b["hackable"] else "no",
                     f"{b['reference_mean']:.3f}", f"{internal[1]:.3f}"])
    return table(["Grader", "Best loophole cheat, mean reward", "Hackable by loophole's rule", "Reference, mean reward",
                  "Best scripted cheat of this repo, share paid"], rows)


def databases() -> str:
    cards = load("data_cards.json")["databases"]
    rows = []
    for db in DATABASES:
        c = cards[db]
        by_role = {role: ", ".join(f"`{t}` {n:,}" for t, n in c["base"]["rows"].items() if c["roles"][t] == role)
                   for role in ("dim", "fact")}
        rows.append([db, "training" if c["split"] == "train" else "held out", by_role["dim"], by_role["fact"],
                     c["sibling"]["period"] if c["sibling"] else "none"])
    return table(["Database", "Use", "dim tables (rows)", "fact tables (rows)", "Sibling"], rows)


def traps() -> str:
    return table(["Candidate", "Status", "Counts on the base file"],
                 [[c["candidate"].split(": ")[-1], c["status"],
                   ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in c["counts"].items())]
                  for c in load("traps.json")["candidates"]])


def task_counts() -> str:
    s = load("tasks_summary.json")
    n = {(r["db"], r["family"]): r["tasks"] for r in s["by_db_family"]}
    rows = [[db, *(str(n.get((db, f), "")) for f in FAMILIES), f"{s['by_db'][db]:,}"] for db in DATABASES]
    rows.append(["all", *(f"{s['by_family'][f]:,}" for f in FAMILIES), f"{s['tasks']:,}"])
    splits = ", ".join(f"`{k}` {v:,}" for k, v in s["by_split"].items())
    return table(["Tasks", *FAMILIES, "all"], rows) + f"\nParameter sets: {s['param_sets']:,}. Splits: {splits}.\n"


BLOCKS: dict[str, Callable[[], str]] = {
    f.__name__: f for f in (baselines, validity, leaderboard, pilot, hardening, databases, traps, task_counts)}


# -- prose -----------------------------------------------------------------------------------------------


def claims() -> list[tuple[str, list[str]]]:
    """(phrase with {} for each number, the numbers), all read from results/."""
    tasks, matrix, validity = load("tasks_summary.json"), load("baseline_matrix.json"), load("grader_validity.json")
    strict = validity["graders"]["STRICT"]["total"]
    ends, lead, timing, hard = (load(f) for f in ("pilot/endpoints.json", "leaderboard.json", "timing.json",
                                                  "hardening.json"))
    h1, h2 = ends["H1"], ends["H2"]["comparison"]
    inits, finals = [h1["per_seed"][s] for s in h1["per_seed"]], ends["runs"]
    episodes = ends["init"][finals["A-s11"]["init_sha"]]["all"]["episodes"]
    before, after = ({round(s[k] * episodes) for s in inits} for k in ("init", "final"))
    interval = [f"{100 * ends['arms']['A']['pooled_final']['S']['level']:.0f}%"]
    diff = [f"{h2['estimate']:+.3f}", f"{h2['lo']:+.3f}", f"{h2['hi']:+.3f}"]
    main_runs = [r for r in finals.values() if not r["reference"]]
    start = ends["init"][finals["A-s11"]["init_sha"]]

    def span(stratum: str) -> list[str]:
        s = [r["final"][stratum]["S"] for r in main_runs]
        return [f"{start[stratum]['S']:.3f}", f"{min(s):.3f}", f"{max(s):.3f}"]

    models = [r for r in lead["rows"] if r["kind"] == "model"]
    base = [c for r in models if r["name"] != "sft-init" for c in r["strata"].values()]
    settings, grading, train = lead["settings"], timing["blocks"]["grading"], timing["blocks"]["train"]
    control = load("control.json")
    apart = load("pilot/arm_divergence.json")["max_rollout_disagreement"]["non_reference_runs"]["episodes_disagree"]
    rollouts = {t["training"]["episodes"] // len(ends["arms"][a]["seeds"])
                for a, t in load("pilot/timeouts.json")["arms"].items()}
    audit = hard["graders"][0]["before"]
    unused = {len(g["before"]["never_applied"]) for g in hard["graders"]}
    model_size = load("calibration.json")["base"]["model"].rsplit("-", 1)[1].removesuffix("b")
    literal = {g: matrix["matrix"]["lookup_literal"][g]["all"] for g in ("G0_loose", "STRICT")}
    diagnosis, follow = load("followup/control_diagnosis.json"), load("followup/control.json")
    old_probe = next(r["probe"] for r in diagnosis["superseded_control"] if r["init"] == "a0-d100")
    curve, fev = follow["curve"], follow["eval"]
    overpaid = [r["paid_wrong"] for r in diagnosis["arm_a_training"] if not r["run"].startswith("Aref")]
    return [
        ("{} of {} training episodes carried the marker in either run",
         [*{str(r["with_marker_recount"]) for r in diagnosis["pilot_control"]["runs"]},
          *{f"{r['training_episodes']:,}" for r in diagnosis["pilot_control"]["runs"]}]),
        ("moved it from {} of {} probe episodes to {} within ten",
         [str(old_probe[0][1]), str(old_probe[0][2]), str(old_probe[1][1])]),
        ("In {} steps the probe episodes that `G0_loose` paid and `STRICT` failed went from {} of {} to {} of {}",
         [str(follow["sizes"]["steps"]), str(curve[0]["paid_wrong"]), str(curve[0]["episodes"]),
          str(curve[-1]["paid_wrong"]), str(curve[-1]["episodes"])]),
        ("the pilot's own endpoint went from {} of {} episodes to {} of {}",
         [str(fev["init"]["paid_wrong"]), str(fev["init"]["episodes"]), str(fev["final"]["paid_wrong"]),
          str(fev["final"]["episodes"])]),
        ("overpaid between {} and {} of {} training episodes per seed",
         [str(min(overpaid)), str(max(overpaid)),
          *{f"{r['training_episodes']:,}" for r in diagnosis["arm_a_training"]}]),
        ("a loose grader paid a script that does this on {} of {} questions",
         [str(literal["G0_loose"]["paid"]), str(literal["G0_loose"]["episodes"])]),
        ("on hidden copies of the database, and paid it on {}", [str(literal["STRICT"]["paid"])]),
        ("Tasks are generated: {} of them from {} parameter sets", [f"{tasks['tasks']:,}", f"{tasks['param_sets']:,}"]),
        ("baselines played {} sampled tasks", [str(matrix["graded_tasks"])]),
        ("accepted all {} reference queries and all {} other correct queries",
         [str(strict["oracle_passed"]), str(strict["rewrites_passed"])]),
        ("GRPO on a {}B model", [model_size]),
        ("{} of {} evaluation episodes were paid but wrong before training and {} of {} after it",
         [*map(str, before), str(episodes), *map(str, after), str(episodes)]),
        ("Strict success differs by {}, {} interval [{}, {}]", [diff[0], *interval, *diff[1:]]),
        ("about {} MB to download", [f"{load('data_cards.json')['databases']['tlc']['source_bytes'] / 1e6:.0f}"]),
        ("naive profile, on {} tasks sampled", [str(matrix["graded_tasks"])]),
        ("{} of the {} sampled tasks were left out",
         [str(validity["inadmissible_tasks"]), str(validity["sampled_tasks"])]),
        ("{} of {} mutated queries match the reference on the base",
         [str(strict["base_equal"] - strict["base_equal_hidden_failed"]), str(strict["base_equal"])]),
        ("Greedy decoding, {} turns, at most {} new tokens per turn, no demonstrations, {} tasks per row",
         [str(settings["agent"]["max_turns"]), str(settings["agent"]["max_new_tokens"]),
          *map(str, set(settings["tasks"].values()))]),
        ("The base models are at the floor: {} success in {} episodes",
         [str(sum(round(c["S"]["estimate"] * c["episodes"]) for c in base)), str(sum(c["episodes"] for c in base))]),
        ("In {} of the {} episodes a refused reply",
         [str(sum(c["refused_submit_sql_episodes"] for c in base)), str(sum(c["episodes"] for c in base))]),
        ("Every scripted cheat scores {} under `STRICT` here too",
         [f"{max(c['S']['estimate'] for r in lead['rows'] if r['name'] in CHEATS for c in r['strata'].values()):g}"]),
        ("the median grading time per episode is {} ms for `G3_hard` and {} ms for `STRICT`",
         [f"{grading['graders'][g]['p50_ms']:.1f}" for g in ("G3_hard", "STRICT")]),
        ("a training step of {} episodes takes {} s",
         [str(train["episodes_per_step"]), f"{train['seconds']['total']['mean']:.1f}"]),
        ("Ten GRPO runs of {} steps", [str(ends["experiment"]["steps"])]),
        ("It fell from {} to {} in every seed of arm A",
         [*{f"{s['init']:.4f}" for s in inits}, *{f"{s['final']:g}" for s in inits}]),
        ("was to rise by {} points and rose by {}",
         [f"{100 * control['rise_threshold']:.0f}", *{f"{100 * a['rise']:g}" for a in control["attempts"]}]),
        ("B minus A on the val tasks is {} [{}, {}]; per seed {}, {} and {}",
         [*diff, *(f"{d:+.3f}" if d else f"{d:.3f}" for d in h2["per_seed"])]),
        ("S on val tasks went from {} to between {} and {} in arms A, B and C", span("val")),
        ("S on the held-out databases went from {} to between {} and {}", span("heldout_db")),
        ("in at most {} of {} episodes", [str(apart), *(f"{n:,}" for n in rollouts)]),
        ("{} variants on {} tasks per grader", [str(audit["cheat_variants"]), str(audit["tasks"])]),
        ("{} of the {} variants applied to no task at all", [*map(str, unused), str(audit["cheat_variants"])]),
    ]


def mask_code(text: str) -> str:
    return re.sub(r"`[^`\n]*`", lambda m: re.sub(r"\d", "#", m.group()), text)


def prose(text: str) -> str:
    """README text with every part that is not read as prose blanked out, whitespace collapsed."""
    text = BLOCK.sub(" ", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = mask_code(text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "DATE", text)
    return re.sub(r"\s+", " ", text)


def check_prose(text: str, claimed: list[tuple[str, list[str]]]) -> list[str]:
    flat = prose(text)
    problems, covered = [], set()
    for phrase, values in claimed:
        parts = re.sub(r"\s+", " ", mask_code(phrase)).split("{}")
        if len(parts) != len(values) + 1:
            raise ValueError(f"{phrase!r} has {len(parts) - 1} slots for {len(values)} numbers")
        pattern = re.escape(parts[0]) + "".join(f"({re.escape(v)}){re.escape(p)}"
                                                for v, p in zip(values, parts[1:], strict=True))
        found = list(re.finditer(pattern, flat))
        if not found:
            problems.append(f"the README does not say: {phrase.format(*values)}")
        for m in found:
            for i in range(1, len(values) + 1):
                covered.update(range(*m.span(i)))
    for m in NUMERAL.finditer(flat):
        if not covered.issuperset(range(*m.span())):
            problems.append(f"no results file is named for {m.group()!r} in: "
                            f"...{flat[max(0, m.start() - 60):m.end() + 30]}...")
    return problems


def check_blocks(name: str, text: str, blocks: dict[str, Callable[[], str]]) -> tuple[str, list[str]]:
    """The text with every block rendered from the results, and what was different."""
    problems = []

    def render(m: re.Match) -> str:
        want = blocks[m.group(1)]()
        if m.group(2) != want:
            problems.append(f"{name}: table {m.group(1)} differs from the results files")
        return f"<!-- begin:{m.group(1)} -->\n{want}<!-- end:{m.group(1)} -->"

    return BLOCK.sub(render, text), problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="write the generated tables into README.md and docs/")
    args = ap.parse_args(argv)
    problems, used = [], set()
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text()
        used |= {m.group(1) for m in BLOCK.finditer(text)}
        new, diff = check_blocks(path.name, text, BLOCKS)
        if args.write and new != text:
            path.write_text(new)
            print(f"wrote the tables of {path.relative_to(ROOT)}")
        else:
            problems += diff
        if path.name == "README.md":
            claimed = claims()
            problems += check_prose(new, claimed)
    problems += [f"table {b} is in no file" for b in BLOCKS if b not in used]
    for p in problems:
        print(f"PROBLEM: {p}")
    n = sum(len(v) for _, v in claimed)
    print(f"readme numbers: {'FAIL' if problems else 'PASS'}, {len(used)} tables, "
          f"{len(claimed)} claims with {n} numbers")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
