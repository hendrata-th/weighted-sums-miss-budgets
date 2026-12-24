"""Shared by the table scripts: paths, and a 'paper versus recomputed' report.

Every script in tables/ recomputes the numbers of one table (or one group of in-text numbers) from the files
under results/ and compares them with the numbers printed in the paper. The paper's numbers are typed into the
scripts as strings, exactly as printed; the recomputed number is rounded the way the paper rounds it and the two
strings are compared. Nothing is edited to match: a difference is printed as MISMATCH together with the unrounded
recomputed value.

    c = Check("Table 5")
    c.add("ws, unsupported recall, sel", "12%", 100 * 0.1243, "{:.0f}%")
    c.add("bud, worst r1 / r2", "13.5 / 9.9", (13.52, 9.91), "{:.1f}")       # a tuple is joined with ' / '
    c.add("pen, seeds beating the sweep", "5/5", "5/5")                      # strings are compared as they are
    sys.exit(c.done())                                                       # prints the report; exit code 0

Options understood by every script (parsed by `options()`):
    --results DIR   the results folder (default: results/ of this repository)
    --json FILE     also write the comparison as JSON (used by check_all.py)
"""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")


def options(argv=None):
    """Return (results_dir, json_file or None) from the command line."""
    argv = sys.argv[1:] if argv is None else argv
    res, js = RESULTS, None
    for i, a in enumerate(argv):
        if a == "--results": res = os.path.abspath(argv[i + 1])
        if a == "--json": js = argv[i + 1]
    return res, js


def load(*parts, results=None):
    """json.load of a file under the results folder: load('graph_small_hosts', 'round01', 'ev_lin.json')."""
    with open(os.path.join(results or options()[0], *parts)) as f:
        return json.load(f)


def half_up(x, nd=0):
    """Round half away from zero (the paper's numbers were rounded by hand from printed summaries)."""
    q = 10 ** nd
    return (int(abs(x) * q + 0.5 + 1e-9) / q) * (1 if x >= 0 else -1)


class Check:
    def __init__(self, title):
        self.title = title; self.items = []

    def add(self, label, paper, value, fmt="{:.1f}", note=""):
        """paper: the string printed in the PDF. value: a number, a tuple of numbers (joined with ' / '), or a string.
        fmt: how the PDF rounds it, e.g. '{:.1f}', '{:.0f}%', '{:.3f}'."""
        if isinstance(value, str): got, raw = value, value
        elif isinstance(value, (tuple, list)):
            got = " / ".join(fmt.format(v) for v in value); raw = " / ".join(f"{v:.6g}" for v in value)
        else: got, raw = fmt.format(value), f"{value:.6g}"
        self.items.append(dict(label=label, paper=str(paper), recomputed=got, raw=raw, ok=str(paper) == got, note=note))

    def done(self):
        w = max([len(i["label"]) for i in self.items] + [5]); wp = max([len(i["paper"]) for i in self.items] + [5])
        wr = max([len(i["recomputed"]) for i in self.items] + [10])
        print(f"== {self.title}")
        print(f"   {'value':<{w}}  {'paper':>{wp}}  {'recomputed':>{wr}}")
        for i in self.items:
            tail = "" if i["ok"] else f"   MISMATCH (unrounded: {i['raw']})"
            if i["note"]: tail += f"   [{i['note']}]"
            print(f"   {i['label']:<{w}}  {i['paper']:>{wp}}  {i['recomputed']:>{wr}}{tail}")
        bad = sum(not i["ok"] for i in self.items)
        print(f"== {self.title}: {len(self.items)} values, {bad} mismatch{'es' if bad != 1 else ''}")
        js = options()[1]
        if js:
            with open(js, "w") as f: json.dump(dict(title=self.title, items=self.items), f, indent=1)
        return 0
