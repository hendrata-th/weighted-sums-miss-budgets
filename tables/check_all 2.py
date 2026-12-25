"""Run every table script and every in-text-number script, and list what does not match the paper.

    python tables/check_all.py                    # recompute from results/ and compare with the PDF
    python tables/check_all.py --results runs     # the same for a rerun written by experiments/*/run.sh
    python tables/check_all.py --only table05     # scripts whose file name contains the text
    python tables/check_all.py --report FILE.md   # also write the comparison as Markdown

Each script (tables/table*.py, tables/text_*.py) prints its own 'paper versus recomputed' report; this script
collects them. A value counts as a mismatch when the recomputed number, rounded as the paper rounds it, is not the
string printed in the paper. Nothing is ever adjusted to match. The exit code is 0 when every script ran (mismatches
are reported, not hidden), 1 when a script failed to run.
"""
import glob, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    res = only = report = None
    for i, a in enumerate(argv):
        if a == "--results": res = os.path.abspath(argv[i + 1])
        if a == "--only": only = argv[i + 1]
        if a == "--report": report = argv[i + 1]
    scripts = sorted(glob.glob(os.path.join(HERE, "table*.py")) + glob.glob(os.path.join(HERE, "text_*.py")))
    if only: scripts = [s for s in scripts if only in os.path.basename(s)]
    rows, failed = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for s in scripts:
            name = os.path.basename(s); js = os.path.join(tmp, name + ".json")
            cmd = [sys.executable, "-B", s, "--json", js] + (["--results", res] if res else [])
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0 or not os.path.exists(js):
                failed.append(name); print(f"FAILED {name}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}"); continue
            d = json.load(open(js)); bad = [i for i in d["items"] if not i["ok"]]
            rows.append((name, d["title"], d["items"], bad))
            print(f"{name:<48} {len(d['items']):>4} values  {len(bad):>3} mismatch{'es' if len(bad) != 1 else ''}")
    n = sum(len(r[2]) for r in rows); nb = sum(len(r[3]) for r in rows)
    print(f"\n{len(rows)} scripts, {n} values compared with the paper, {nb} mismatches" + (f", {len(failed)} scripts FAILED: {' '.join(failed)}" if failed else ""))
    for name, title, items, bad in rows:
        for i in bad:
            print(f"  {name}: {i['label']}: paper {i['paper']}, recomputed {i['recomputed']} (unrounded {i['raw']})" + (f" [{i['note']}]" if i["note"] else ""))
    if report:
        with open(report, "w") as f:
            f.write("# Paper versus recomputed\n\nWritten by `python tables/check_all.py --report`. Every number is recomputed from the files under `results/` "
                    "and compared, after rounding as the paper rounds it, with the string printed in the paper.\n\n"
                    f"{len(rows)} scripts, {n} values, {nb} mismatches.\n\n")
            if nb:
                f.write("## Mismatches\n\n| script | value | paper | recomputed | unrounded | note |\n|---|---|---|---|---|---|\n")
                for name, title, items, bad in rows:
                    for i in bad: f.write(f"| `{name}` | {i['label']} | {i['paper']} | {i['recomputed']} | {i['raw']} | {i['note']} |\n")
                f.write("\n")
            f.write("## Scripts\n\n| script | covers | values | mismatches |\n|---|---|---|---|\n")
            for name, title, items, bad in rows: f.write(f"| `{name}` | {title} | {len(items)} | {len(bad)} |\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
