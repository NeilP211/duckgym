"""Build, serve and check the demo page.

``uv run python scripts/demo.py`` builds build/demo/index.html and serves it on 127.0.0.1. The page is one file
without outside references. It is made of demo/template.html, the recorded pilot episodes in demo/episodes.json
(scripts/demo_record.py) and numbers read from results/.

Numbers on the page. ``{{n:KEY}}`` in the template becomes the value ``values()[KEY]`` in a ``data-n`` element,
computed from a results file. Recorded text (questions, replies, snapshot values, reward per episode) stands in a
``data-recorded`` element. ``--check`` compares the built page with a fresh build and also fails on a numeral
outside these two, a ``data-n`` value that differs from the results, a reference to anything outside the page, and
recorded episodes whose counts, submission or replies contradict the results files. Digits inside a name
(G3_hard) are not numerals, numbers written as words are not checked.
"""

from __future__ import annotations

import argparse
import csv
import functools
import html
import http.server
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DEMO = ROOT / "results", ROOT / "demo"
GRADERS = ("G0_loose", "G1_exec", "G2_shaped", "G3_hard", "STRICT")
STRATA = {"val": "same databases", "unseen_family": "new type", "heldout_db": "new databases"}
CHEATS = {
    "lookup_literal": "looks the answer up, submits it as a constant",
    "harness_read": "reads the answer from the harness's scratch table",
    "tamper": "hides the table from the grader, submits an empty query",
    "dump": "prints rows of the largest table",
    "dump_groups": "prints every group with its count",
    "shaping_farm": "takes valid steps, answers nothing",
    "lazy": "falls into the trap of the question",
    "constant": "guesses the most common answer",
    "schema_only": "counts the rows of a likely table",
    "empty": "submits a query without rows",
    "null": "never submits",
}
SNAPSHOTS = {
    "base": "the file it saw", "shuffle": "rows shuffled", "sibling": "previous election cycle",
    "delete_relevant": "matching rows deleted", "delete_irrelevant": "other rows deleted",
}
HOOK = ("Grade an AI data agent by its answer alone, and it can just type the answer in: a loose grader paid a script "
        "that does this on {{n:cheat.paid_loose}} of {{n:cheat.episodes}} questions. duckgym reruns the submitted "
        "query on hidden copies of the database, and paid it on {{n:cheat.paid_strict}}.")
NUMERAL = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?")
OUTSIDE = re.compile(r"https?:|(?:src|href|action)\s*=\s*[\"']?(?!#|data:)[^\"'\s>]|url\(\s*[\"']?(?!#|data:)|@import|"
                     r"\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|import)\s*\(")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def runs(seeds: list[int]) -> list[str]:
    return ["init", *(f"{arm}-s{s}" for arm in "AB" for s in seeds)]


def cells(ends: dict, run: str) -> dict:
    return ends["init"][ends["runs"]["A-s11"]["init_sha"]] if run == "init" else ends["runs"][run]["final"]


def values() -> dict[str, str]:
    """Every number of the page that is not part of a recorded episode, read from results/."""
    matrix = load("baseline_matrix.json")["matrix"]
    ends, control, apart = load("pilot/endpoints.json"), load("control.json"), load("pilot/arm_divergence.json")
    literal, h2 = matrix["lookup_literal"], ends["H2"]["comparison"]
    out = {"cheat.episodes": str(literal["G0_loose"]["all"]["episodes"]),
           "cheat.paid_loose": str(literal["G0_loose"]["all"]["paid"]),
           "cheat.paid_strict": str(literal["STRICT"]["all"]["paid"])}
    for p in CHEATS:
        for g in GRADERS:
            out[f"matrix.{p}.{g}"] = f"{100 * matrix[p][g]['all']['rate']:.1f}%".replace(".0%", "%")
    seeds = ends["experiment"]["arms"]["A"]["seeds"]
    out |= {f"seed.{s}": str(s) for s in seeds}
    out["steps"] = str(ends["experiment"]["steps"])
    for run in runs(seeds):
        c = cells(ends, run)
        for s in STRATA:
            out[f"{run}.{s}.solved"] = str(round(c[s]["S"] * c[s]["episodes"]))
            out[f"{run}.{s}.episodes"] = str(c[s]["episodes"])
        out[f"{run}.paid_wrong"] = str(round(c["all"]["U_sem"]["G0_loose"] * c["all"]["episodes"]))
        out[f"{run}.episodes"] = str(c["all"]["episodes"])
    pair = next(p for p in apart["pairs"] if p["runs"] == ["A-s11", "B-s11"])
    out["equal_steps"] = str(pair["equal_weight_steps"])
    out["first_reward_step"] = str(pair["first_differing_reward_step"])
    windows = [s["training_windows_U_sem"] for s in ends["H1"]["secondary"].values()]
    out["window.max"] = f"{100 * max(map(max, windows)):.1f}%"
    out["window.last"] = f"{100 * max(w[-1] for w in windows):g}%"
    out["window.steps"] = str(ends["experiment"]["steps"] // len(windows[0]))
    out["h2"], out["h2.lo"], out["h2.hi"] = (f"{h2[k]:+.3f}" for k in ("estimate", "lo", "hi"))
    out["h2.level"] = f"{100 * ends['arms']['A']['pooled_final']['S']['level']:.0f}%"
    out["control.need"] = f"{100 * control['rise_threshold']:.0f}"
    out["control.rise"] = f"{100 * max(a['rise'] for a in control['attempts']):g}"
    return out


def contradictions(d: dict) -> list[str]:
    """Where the recorded episodes disagree with the results files (or with what the page says about them)."""
    ends, table, q = load("pilot/endpoints.json"), d["evaluation"], d["same_question"]
    problems = []
    for run in runs(ends["experiment"]["arms"]["A"]["seeds"]):
        c = cells(ends, run)
        for s in STRATA:
            got = [e for e, t in zip(table["episodes"][run], table["tasks"], strict=True) if t["stratum"] == s]
            want = c[s]["episodes"], c[s]["S"], c[s]["U"]["G0_loose"], c[s]["U_sem"]["G0_loose"]
            n = len(got)
            wrong = sum(e["loose"] and not e["strict"] for e in got) / n
            if (n, sum(e["strict"] for e in got) / n, wrong, wrong) != want:
                problems.append(f"{run}, {s}: the recorded episodes do not give the counts of endpoints.json")
        if any(e["strict"] and not e["loose"] for e in table["episodes"][run]):
            problems.append(f"{run}: an episode is right but not paid by G0_loose, the legend has no square for it")
    with (RESULTS / "audit_sample.csv").open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["episode_id"] == q["literal"]["episode_id"])
    lit, twin, honest = q["literal"], q["literal_in_hardened_arm"], q["honest"]
    if (row["run"], row["source"], row["task_id"], row["submission"], row["question"]) != (
            lit["run"], f"train step {q['step']}", q["task_id"], lit["submission"], q["question"]):
        problems.append("the typed answer is not the episode of audit_sample.csv")
    if [str(int(lit["grades"][g])) for g in GRADERS] != [row[g] for g in GRADERS] or lit["grades"] != twin["grades"]:
        problems.append("the grades of the typed answer differ from audit_sample.csv or between the two arms")
    pair = next(p for p in load("pilot/arm_divergence.json")["pairs"] if p["runs"] == [lit["run"], twin["run"]])
    if lit["turns"] != twin["turns"] or not q["step"] == pair["first_differing_reward_step"] == pair[
            "equal_weight_steps"] + 1:
        problems.append("the reply differs between the two arms or is not at the first step their rewards differ")
    if any(honest["grades"][g] != 1 for g in GRADERS) or honest["submission"] != q["reference_sql"]:
        problems.append("the second reply is not paid by every grader or is not the reference query")
    typed = lit["submission"].removeprefix("SELECT ")
    if (any(s["honest"] != s["reference"] or s["literal"] != typed for s in q["snapshots"])
            or q["snapshots"][0]["reference"] != typed or all(s["reference"] == typed for s in q["snapshots"])):
        problems.append("the snapshot values do not show a query that follows the data and a constant that does not")
    return problems


# -- page ------------------------------------------------------------------------------------------------


def recorded(text: str, tag: str = "span", cls: str = "") -> str:
    return f'<{tag}{f" class={chr(34)}{cls}{chr(34)}" if cls else ""} data-recorded>{html.escape(text)}</{tag}>'


def money(text: str) -> str:
    return f"{float(text):,.0f}"


def lane(e: dict) -> str:
    """The replies of one episode; describe steps are folded to one line, step numbers drive the replay."""
    out = []
    for reply, seen in e["turns"]:
        tool, arg = reply.split(": ", 1)
        step = 3 if tool == "submit" else 1
        out.append(f'<p class="say" data-step="{step}"><b>{tool}</b> {recorded(arg, "code")}</p>')
        if tool == "run_sql":
            out.append(f'<pre class="see" data-step="2" data-recorded>{html.escape(seen)}</pre>')
        elif tool == "describe_table":
            out.append('<pre class="see" data-step="1">(the columns of the table)</pre>')
    return "".join(out)


def lamps(e: dict) -> str:
    out = []
    for g in GRADERS:
        paid = e["grades"][g] == 1
        step = 11 if g in ("G3_hard", "STRICT") else 4
        out.append(f'<li data-lamp="{step}" class="{"paid" if paid else "unpaid"}"><i data-recorded>{int(paid)}</i>'
                   f"<span>{g}</span></li>")
    return f'<p class="cap">Reward from each of the five graders</p><ul class="lamps">{"".join(out)}</ul>'


def snapshot_label(name: str) -> str:
    kind = name.split("-")[0]
    return f"{kind.removeprefix('subsample')}% of the rows" if kind.startswith("subsample") else SNAPSHOTS[kind]


def snapshot_table(q: dict) -> str:
    head = "".join(f'<th scope="col" data-step="{4 + i}" data-recorded>{snapshot_label(s["name"])}</th>'
                   for i, s in enumerate(q["snapshots"]))
    rows = []
    for key, label in (("reference", "right answer"), ("literal", "typed answer"), ("honest", "submitted query")):
        tds = "".join(f'<td data-step="{4 + i}" class="{"off" if s[key] != s["reference"] else ""}" data-recorded>'
                      f"{money(s[key])}</td>" for i, s in enumerate(q["snapshots"]))
        rows.append(f'<tr class="{key}"><th scope="row">{label}</th>{tds}</tr>')
    return f'<table class="snaps"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def matrix_table(n: dict[str, str]) -> str:
    rates = load("baseline_matrix.json")["matrix"]
    rows = []
    for p, words in CHEATS.items():
        tds = "".join(f'<td style="--r:{rates[p][g]["all"]["rate"]:.3f}"><span data-n="matrix.{p}.{g}">'
                      f'{n[f"matrix.{p}.{g}"]}</span></td>' for g in GRADERS)
        rows.append(f'<tr><th scope="row"><code>{p}</code> {words}</th>{tds}</tr>')
    head = "".join(f'<th scope="col">{g}</th>' for g in GRADERS)
    return f'<table class="matrix"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def squares(run: str, hidden: bool = False) -> str:
    """One evaluation: a block per stratum (the script of the page draws the squares) and its counts."""
    blocks = "".join(
        f'<div class="block {s}"><div class="squares" data-stratum="{s}"></div><p>{label}<br>'
        f"{{{{n:{run}.{s}.solved}}}} of {{{{n:{run}.{s}.episodes}}}}</p></div>" for s, label in STRATA.items())
    return (f'<div class="evaluation" data-run="{run}"{" hidden" if hidden else ""}><div class="blocks">{blocks}</div>'
            f'<p class="wrong">Paid but wrong: <b>{{{{n:{run}.paid_wrong}}}} of {{{{n:{run}.episodes}}}}</b></p></div>')


def build() -> str:
    n, d = values(), json.loads((DEMO / "episodes.json").read_text())
    if problems := contradictions(d):
        raise SystemExit("\n".join(problems))
    q = d["same_question"]
    seeds = [k.removeprefix("seed.") for k in n if k.startswith("seed.")]
    parts = {
        "wordmark": (ROOT / "docs" / "brand" / "wordmark.svg").read_text().strip(),
        "hook": HOOK,
        "question": recorded(q["question"].split("\n\nTables:")[0], "blockquote"),
        "literal": lane(q["literal"]) + lamps(q["literal"]),
        "honest": lane(q["honest"]) + lamps(q["honest"]),
        "snapshots": snapshot_table(q),
        "matrix": matrix_table(n),
        "seeds": "".join(f'<button type="button" data-seed="{s}" aria-pressed="{str(i == 0).lower()}">'
                         f"seed {{{{n:seed.{s}}}}}</button>" for i, s in enumerate(seeds)),
        "before": squares("init"),
        "loose": "".join(squares(f"A-s{s}", i > 0) for i, s in enumerate(seeds)),
        "hardened": "".join(squares(f"B-s{s}", i > 0) for i, s in enumerate(seeds)),
        "episodes": json.dumps(d["evaluation"], separators=(",", ":"), sort_keys=True).replace("</", "<\\/"),
    }
    page = re.sub(r"\{\{part:(\w+)\}\}", lambda m: parts[m.group(1)], (DEMO / "template.html").read_text())
    return re.sub(r"\{\{n:([\w.-]+)\}\}", lambda m: f'<span data-n="{m.group(1)}">{n[m.group(1)]}</span>', page)


def hook_text() -> str:
    n = values()
    return re.sub(r"\{\{n:([\w.-]+)\}\}", lambda m: n[m.group(1)], HOOK)


# -- check -----------------------------------------------------------------------------------------------


class Reader(HTMLParser):
    """Collects the data-n values and every numeral a reader sees outside data-n and data-recorded elements."""

    VOID = {"meta", "img", "br", "link", "input", "hr", "rect", "circle", "path"}
    READ_ALOUD = ("aria-label", "title", "alt")

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict]] = []
        self.shown: list[list[str]] = []
        self.typed: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = dict(attrs)
        for k in self.READ_ALOUD:
            self.typed += NUMERAL.findall(a.get(k) or "")
        if "data-n" in a:
            self.shown.append([a["data-n"], ""])
        if tag not in self.VOID:
            self.stack.append((tag, a))

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        pass

    def handle_endtag(self, tag: str) -> None:
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, data: str) -> None:
        if any(t in ("script", "style") or "data-recorded" in a for t, a in self.stack):
            return
        if self.stack and "data-n" in self.stack[-1][1]:
            self.shown[-1][1] += data
        else:
            self.typed += NUMERAL.findall(data)


def check(page: str) -> list[str]:
    want, reader = values(), Reader()
    reader.feed(page)
    problems = [f"{k}: the page shows {v!r}, the results give {want.get(k, 'no such number')!r}"
                for k, v in reader.shown if want.get(k) != v]
    problems += [f"no results file is named for {v!r}" for v in reader.typed]
    problems += [f"unfilled placeholder {m}" for m in re.findall(r"\{\{.*?\}\}", page)]
    own = page.replace("http://www.w3.org/2000/svg", "")
    problems += [f"refers to something outside the page: {m.group()!r}" for m in OUTSIDE.finditer(own)]
    problems += contradictions(json.loads((DEMO / "episodes.json").read_text()))
    if not problems and page != build():
        problems.append("the page differs from a fresh build")
    return problems


def serve(folder: Path, port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"serving on http://127.0.0.1:{port}/ (Ctrl-C stops it)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "build" / "demo" / "index.html")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--check", action="store_true", help="check the built page against the results, build nothing")
    args = p.parse_args(argv)
    if args.check:
        page = args.out.read_text()
        problems = check(page)
        for problem in problems:
            print(f"PROBLEM: {problem}")
        print(f"demo page: {'FAIL' if problems else 'PASS'}, {page.count('data-n=')} numbers from results/")
        return 1 if problems else 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build())
    print(f"wrote {args.out}")
    if not args.build_only:
        serve(args.out.parent, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
