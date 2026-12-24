"""Run times and counts of Appendix F.7 ("Compute"), compared with the stored timings of the experiment rounds.

Sentences covered: the whole paragraph of Appendix F.7 except its last sentence on NSGA-II, and the sentences that
restate two of its numbers: "about 2.4 minutes per run" (Appendix F.1, per-host fine-tuning) and "the highest takes
up to 2.6 CPU hours per host at N = 200" (Appendix F.6, block search).

Checked elsewhere, not repeated here:
  tables/text_sec7_1_published.py   "about 2.5 seconds per KP50 instance ... about 50 seconds per KP100 instance and
                                    105 seconds per KP200 instance" (NSGA-II, last sentence of F.7), and "2 seconds
                                    per instance at n = 100 and 20-50 seconds at n = 200" (exact knapsack fronts,
                                    Section 7.1 and Appendix F.1).
Not stored anywhere in results/ (listed below as "not determined by the logs"): the GPU model, the two run times of
the karate certificate (Appendix A.3 and F.7; the scripts are exact/karate/karate_onesolve.py and karate_low.py, which
print their own run time), and "about 13 seconds per instance" for the TSP13 fronts (Appendix F.3).

Files read:
  results/summaries/timings.json            times and counts taken from the raw run logs of the eleven rounds by
                                            tables/summarise/extract_timings.py (the raw logs are not in the
                                            repository). Per round: start, end, wall time, number of GPUs, and per
                                            job its name, run time and, for a training job, the clock of its
                                            training loop at the last step. With --results DIR the file is taken
                                            from DIR/summaries if it is there, and otherwise from this repository:
                                            the paper's times are those of the original runs.
  results/graph_large_hosts/round07/big_block_e*_k*_*.json, big_hosts.json     block search, field 'secs'
  results/graph_large_hosts/round04/big_ref_*.json, results/graph_real_networks/round06 and round07/grid_ref_*.json
                                            stealthsolve, field 'secs'
  results/graph_real_networks/round06/grid_exact_case{30,39,57}.json            exact mixed-integer fronts, field 'secs'
  data/kp3/kp3_exact.json, kp3_exact11.json the two sets of exact three-objective programs, field 'secs' per instance

How the numbers are computed:
  * A batch is one round. Round 2 and its five-times-longer run were started two minutes apart on different GPUs
    and count as one batch: its wall time runs from the first start to the last end, and its GPUs add up.
  * Wall time of a batch: the 'total time' line of its log (round 5: the dates printed in its log).
  * Run time of a training run: the clock of its training loop at the last logged step (the per-job logs; this is
    also what the rounds' own summaries report as "minutes per run"). The run time of the whole job printed in the
    round's log is 0.1 to 0.2 minutes longer (start-up, last checkpoint); where that changes a printed digit the
    note says so. "About N minutes" for one kind of run is the mean over the runs of that kind; a rate "per 15k
    steps" is 15,000 x (sum of run times) / (sum of steps).
  * Rounding: minutes to whole minutes and hours to one decimal, as printed. "About an hour" and "about two hours"
    are compared to the nearest whole hour, "about half an hour" to the nearest half hour, "under 3 hours" as the
    next whole hour above the largest value. Ranges are compared at both ends. Nothing is widened to make a value
    agree: the notes give the unrounded values.

    python tables/text_appF7_compute.py [--results DIR] [--json FILE]
"""
import calendar, glob, json, math, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check import Check, options, load, DATA, RESULTS

WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
NOLOG = "not determined by the logs"


def word(n): return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def epoch(s): return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))


def mean(v): return sum(v) / len(v)


def hours_word(h):
    """A duration to the nearest whole hour, in the paper's words."""
    n = int(math.floor(h + 0.5))
    return "about an hour" if n == 1 else f"about {word(n)} hours"


def main():
    res = options()[0]
    c = Check("Appendix F.7: compute")
    try: T = load("summaries", "timings.json")
    except FileNotFoundError: T = load("summaries", "timings.json", results=RESULTS)     # the original runs
    logs(c, T)
    cpu(c, res)
    return c.done()


def logs(c, T):
    R = {r["round"]: r for r in T["rounds"]}

    def jobs(rn, pattern, kind="training"):
        return [j for j in R[rn]["jobs"] if j["kind"] == kind and re.match(pattern, j["name"])]

    def loop_min(js): return [j["train_seconds"] / 60 for j in js]

    def job_min(js): return [j["seconds"] / 60 for j in js if "seconds" in j]

    def rate15k(js): return 15000 * sum(j["train_seconds"] for j in js) / sum(j["steps"] for j in js) / 60

    def ksteps(js): return "/".join(f"{s // 1000}k" for s in sorted({j["steps"] for j in js}))

    # ---- batches: rounds that ran at the same time are one batch
    batches = []
    for r in T["rounds"]:
        mates = {m["round"] for m in r.get("ran_at_the_same_time_as", [])}
        hit = [b for b in batches if mates & {q["round"] for q in b}]
        if hit: hit[0].append(r)
        else: batches.append([r])

    def gpus(b):
        common = sum(m["gpus_in_common"] for r in b for m in r.get("ran_at_the_same_time_as", [])) // 2
        return sum(r["gpus_at_a_time"] for r in b) - common

    def wall(b):
        if len(b) == 1: return b[0]["wall_seconds"]
        return max(epoch(r["end"]) for r in b) - min(epoch(r["start"]) for r in b)

    c.add("GPU model", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", NOLOG,
          note="a description of the hardware: the logs name the GPUs by index only")
    c.add("GPUs of the server", "eight", word(max(r.get("gpus_visible", 0) for r in T["rounds"])),
          note="the logs of rounds 6 to 11 print the number of GPUs the machine shows")
    c.add("number of batches", "eleven", word(len(batches)),
          note="round 2 and its longer run, started two minutes apart, are one batch")
    g9 = [gpus(b) for b in batches[:9]]
    c.add("first nine batches: how many used three GPUs at a time", "Six", word(sum(g == 3 for g in g9)).capitalize(),
          note="GPUs per batch: " + " ".join(str(g) for g in g9))
    rest = sorted(g for g in g9 if g != 3)
    allg = max(r.get("gpus_visible", 0) for r in T["rounds"])
    said = ", ".join(word(g) for g in rest[:-1]) + " and " + ("all " if rest and rest[-1] == allg else "") + word(rest[-1]) if rest else "none"
    c.add("first nine batches: GPUs used by the other three", "five, seven and all eight", said,
          note="seven: round 2 on three GPUs and its longer run on four others, at the same time")

    # ---- wall time of the batches
    for i, p in ((0, "17"), (1, "65"), (2, "93")):
        note = ""
        if len(batches[i]) > 1:
            note = "first start to last end of its two runs; their own totals: " + " and ".join(f"{r['wall_seconds'] / 60:.1f}" for r in batches[i]) + " min"
        c.add(f"batch {i + 1}: minutes of wall time", p, wall(batches[i]) / 60, "{:.0f}", note=note)
    for i, p in ((3, "6.8"), (4, "4.0"), (5, "6.1"), (6, "4.3")):
        c.add(f"batch {i + 1}: hours of wall time", p, wall(batches[i]) / 3600, "{:.1f}")
    c.add("batch 7: jobs", "911", str(R["round07"]["n_jobs"]),
          note=", ".join(f"{v} {k}" for k, v in R["round07"]["n_jobs_by_kind"].items()))

    # ---- batch 8: knapsack at 100 and 200 items
    r8 = R["round08"]
    c.add("100- and 200-item batch (8): jobs", "50", str(r8["n_jobs"]), note=", ".join(f"{v} {k}" for k, v in r8["n_jobs_by_kind"].items()))
    c.add("100- and 200-item batch (8): GPUs", "three", word(r8["gpus_at_a_time"]))
    c.add("100- and 200-item batch (8): minutes of wall time", "71", r8["wall_seconds"] / 60, "{:.0f}")
    a, b = jobs("round08", r"train_p8_100_"), jobs("round08", r"train_p8_200_")
    la = loop_min(a); first = sorted(a, key=lambda j: j["end"])[:-1]            # all but the run that ended last
    c.add(f"{ksteps(a)}-step fine-tune at n = 100, minutes (mean of {len(a)} runs)", "34", mean(la), "{:.0f}",
          note=f"range {min(la):.1f} to {max(la):.1f}; the {len(first)} runs that ran side by side: mean {mean(loop_min(first)):.1f} "
               f"(the last one started as they ended); run time of the jobs as printed in the round's log: mean {mean(job_min(a)):.1f}, "
               f"of those {len(first)}: {mean(job_min(first)):.1f}")
    lb = loop_min(b)
    c.add(f"{ksteps(b)}-step fine-tune at n = 200, minutes (mean of {len(b)} runs)", "21", mean(lb), "{:.0f}", note=f"range {min(lb):.1f} to {max(lb):.1f}")

    # ---- batch 9: the 30k-step follow-up
    r9 = R["round09"]; ft = jobs("round09", r"train_")
    c.add(f"{ksteps(ft)}-step follow-up (batch 9): fine-tunes", "28", str(len(ft)))
    later = len([j for j in r9["jobs"] if j["kind"] == "evaluation" and j["phase"] > 1])
    span = (max(epoch(j["end"]) for j in ft) - min(epoch(j["end"]) - j["seconds"] for j in ft)) / 3600
    c.add("30k-step follow-up (batch 9): hours of wall time", "5.0", r9["wall_seconds"] / 3600, "{:.1f}",
          note=f"the whole batch, as for the other batches; its {len(ft)} fine-tunes alone, first start to last end: {span:.2f} h; "
               f"the {later} evaluations that follow and the summary take the rest")
    c.add("30k-step follow-up (batch 9): hours of run time summed over its fine-tunes", "52", sum(loop_min(ft)) / 60, "{:.0f}",
          note=f"with its {r9['n_jobs'] - len(ft)} evaluations: {r9['run_seconds_summed'] / 3600:.1f} h")
    for n, p in ((100, "0.9 to 1.7"), (200, "2.0 to 2.3")):
        v = [x / 60 for x in loop_min(jobs("round09", rf"train_p9_{n}_"))]
        c.add(f"30k-step follow-up: hours per run at n = {n} (shortest to longest of {len(v)})", p, f"{min(v):.1f} to {max(v):.1f}",
              note=f"{min(v):.3f} to {max(v):.3f}")

    # ---- batch 10: three objectives
    r10 = R["round10"]; ft = jobs("round10", r"train_")
    c.add(f"three-objective batch (10): {ksteps(ft)}-step fine-tunes", "nine", word(len(ft)),
          note=f"at most {r10['gpu_jobs_at_a_time']} jobs at a time: all of them ran together")
    c.add("three-objective batch (10): evaluations", "27", str(len(jobs("round10", r"", "evaluation"))))
    c.add("three-objective batch (10): minutes of wall time", "52", r10["wall_seconds"] / 60, "{:.0f}")
    v = loop_min(ft)
    c.add("three-objective batch (10): minutes per fine-tune (shortest to longest)", "33 to 40", f"{min(v):.0f} to {max(v):.0f}",
          note=f"{min(v):.1f} to {max(v):.1f}")

    # ---- batch 11: matched controls
    r11 = R["round11"]; ft = jobs("round11", r"train_")
    m3, m2 = jobs("round11", r"train_p11m3_"), jobs("round11", r"train_p11m2_")
    c.add(f"matched-control batch (11): {ksteps(ft)}-step fine-tunes", "32", str(len(ft)))
    c.add("matched-control batch (11): fine-tunes with three objectives", "12", str(len(m3)))
    c.add("matched-control batch (11): fine-tunes with two objectives", "20", str(len(m2)))
    c.add("matched-control batch (11): evaluations", "39", str(len(jobs("round11", r"", "evaluation"))))
    c.add("matched-control batch (11): wall time", "about two hours", hours_word(r11["wall_seconds"] / 3600),
          note=f"{r11['wall_seconds'] / 3600:.2f} h")
    c.add("matched-control batch (11): hours of run time summed over its fine-tunes", "22", sum(loop_min(ft)) / 60, "{:.0f}",
          note=f"with its evaluations and the scoring: {r11['run_seconds_summed'] / 3600:.1f} h")
    for js, lab, p in ((m3, "three", "36 to 48"), (m2, "two", "32 to 44")):
        v = loop_min(js)
        c.add(f"matched-control batch (11): minutes per fine-tune, {lab} objectives (shortest to longest)", p,
              f"{min(v):.0f} to {max(v):.0f}", note=f"{min(v):.1f} to {max(v):.1f}")

    # ---- single runs on KP50 (rounds 3 to 6), per-host graph fine-tunes (round 7), TSP (round 6)
    pm = {"round 3 (20 fine-tunes of 15k steps)": jobs("round03", r"train_p_"),
          "round 4 (12 from scratch, 6 fine-tunes of 60k steps)": jobs("round04", r"train_(psc|pftL)_"),
          "round 5 (10 from scratch, 10 fine-tunes of 30k steps; eight GPUs)": jobs("round05", r"train_(pRsc|pRft)_"),
          "round 6 (4 from scratch)": jobs("round06", r"train_psc_")}
    allpm = [j for js in pm.values() for j in js]
    c.add(f"PMOCO on KP50: minutes per 15k steps (all {len(allpm)} training runs of rounds 3 to 6)", "30", rate15k(allpm), "{:.0f}",
          note="; ".join(f"{k}: {rate15k(js):.1f}" for k, js in pm.items()))
    sc = {"round 4": jobs("round04", r"train_psc_"), "round 5": jobs("round05", r"train_pRsc_"), "round 6": jobs("round06", r"train_psc_")}
    allsc = [j for js in sc.values() for j in js]
    c.add(f"PMOCO on KP50: hours of a {ksteps(allsc)}-step run from scratch (mean of all {len(allsc)} such runs)", "5.6", mean(loop_min(allsc)) / 60, "{:.1f}",
          note="; ".join(f"{k}: {mean(loop_min(js)) / 60:.2f} ({len(js)} runs, {min(loop_min(js)) / 60:.1f} to {max(loop_min(js)) / 60:.1f})" for k, js in sc.items()))
    f30 = jobs("round05", r"train_pRft_"); v = loop_min(f30)
    c.add(f"PMOCO on KP50: a {ksteps(f30)}-step fine-tune (mean of the {len(f30)} such runs, round 5)", "about an hour", hours_word(mean(v) / 60),
          note=f"{mean(v):.0f} min ({min(v):.0f} to {max(v):.0f}); the 60k-step fine-tunes of round 4: "
               f"{mean(loop_min(jobs('round04', r'train_pftL_'))) / 2:.0f} min per 30k steps")
    km = {"round 1 (3k steps)": jobs("round01", r"train_k_"), "round 2 (3k steps)": jobs("round02", r"train_k_"),
          "round 2, longer run (15k)": jobs("round02_long", r"train_k_"), "round 3 (15k)": jobs("round03", r"train_k3_"),
          "round 4, entropy runs (15k)": jobs("round04", r"train_k4_"), "round 4, PMOCO's instances (15k)": jobs("round04", r"train_kpm_"),
          "round 5, PMOCO's instances (15k)": jobs("round05", r"train_kpmR_"), "round 5 (3k)": jobs("round05", r"train_k5R_")}
    allkm = [j for js in km.values() for j in js]
    c.add(f"our knapsack model: minutes per 15k steps (all {len(allkm)} training runs of rounds 1 to 5)", "18", rate15k(allkm), "{:.0f}",
          note="; ".join(f"{k}: {rate15k(js):.1f}" for k, js in km.items()))
    h7 = jobs("round07", r"train_h7_"); v = loop_min(h7)
    ft7 = loop_min([j for j in h7 if "_scr_" not in j["name"]])
    c.add(f"per-host graph fine-tune of {ksteps(h7)} steps: minutes (mean of the {len(h7)} per-host runs of round 7)", "2.4", mean(v), "{:.1f}",
          note=f"range {min(v):.1f} to {max(v):.1f}; the {len(ft7)} runs from trained models {mean(ft7):.2f}, the {len(v) - len(ft7)} from random weights "
               f"{mean(loop_min([j for j in h7 if '_scr_' in j['name']])):.2f}; run time of the jobs as printed in the round's log: mean {mean(job_min(h7)):.2f}")
    tf = jobs("round06", r"train_t_ft_"); v = loop_min(tf); half = math.floor(2 * mean(v) / 60 + 0.5) / 2
    quick = loop_min([j for j in tf if re.match(r"train_t_ft_(ws|tch)_", j["name"])]); slow = loop_min([j for j in tf if not re.match(r"train_t_ft_(ws|tch)_", j["name"])])
    c.add(f"TSP fine-tune of {ksteps(tf)} steps (mean of the {len(tf)} runs of round 6)", "about half an hour",
          "about half an hour" if half == 0.5 else f"about {half:g} hours",
          note=f"{mean(v):.0f} min: {mean(quick):.0f} min for ws and tch, {mean(slow):.0f} min for tchI, bud and pen (range {min(v):.0f} to {max(v):.0f})")


def cpu(c, res):
    def secs(*parts):
        return {os.path.basename(f)[:-5]: json.load(open(f))["secs"] for f in sorted(glob.glob(os.path.join(res, *parts)))}

    # ---- block search on the large hosts (round 7): CPU time = sum of the jobs' seconds, one thread each
    blocks = secs("graph_large_hosts", "round07", "big_block_e*_k*_*.json")
    if blocks:
        N = {h["id"]: h["N"] for h in load("graph_large_hosts", "round07", "big_hosts.json")}
        per = {}
        for name, s in blocks.items():
            e, k, h = map(int, re.match(r"big_block_e(\d+)_k(\d+)_(\d+)$", name).groups())
            per[(e, h)] = per.get((e, h), 0.0) + s
        top = max(e for e, _ in per)
        big = max(N.values())
        worst = max(v for (e, h), v in per.items() if e == top and N[h] == big) / 3600
        allv = max(sum(v for (e, h), v in per.items() if h == hh) for hh in N) / 3600
        c.add(f"block search: CPU-hours per N = {big} host at the highest effort level (largest)", "2.6", worst, "{:.1f}",
              note=f"the three effort levels together: up to {allv:.1f} per host")
        c.add(f"block search: CPU-hours in all ({len(blocks)} jobs, three effort levels, 20 hosts)", "30", sum(blocks.values()) / 3600, "{:.0f}",
              note="by effort level: " + ", ".join(f"{sum(v for (e, h), v in per.items() if e == ee) / 3600:.1f}" for ee in sorted({e for e, _ in per})))
    else:
        c.add("block search: CPU-hours", "2.6", "no block-search files in the results folder")
    # ---- stealthsolve references: large hosts (round 4) and real networks with their look-alikes (rounds 6, 7)
    ss = {}
    for parts in (("graph_large_hosts", "round04", "big_ref_*.json"), ("graph_real_networks", "round06", "grid_ref_*.json"),
                  ("graph_real_networks", "round07", "grid_ref_*.json")):
        ss.update({parts[1] + "/" + k: v for k, v in secs(*parts).items()})
    if ss:
        m = max(ss.values()) / 3600; real = max(v for k, v in ss.items() if "grid_ref" in k) / 3600
        c.add(f"stealthsolve: hours per host (largest of {len(ss)} stored runs)", "under 3", f"under {math.floor(m) + 1}",
              note=f"largest {m:.2f} h (a large host with N = 200); real networks and look-alikes: at most {real:.2f} h")
    else:
        c.add("stealthsolve: hours per host", "under 3", "no stealthsolve files in the results folder")
    # ---- exact mixed-integer fronts of the three power grids (round 6)
    for name, p, unit, fmt in (("case30", "13", 60, "{:.0f}"), ("case39", "7", 60, "{:.0f}"), ("case57", "1.9", 3600, "{:.1f}")):
        try: d = load("graph_real_networks", "round06", f"grid_exact_{name}.json")
        except FileNotFoundError: c.add(f"exact mixed-integer front of {name}", p, "file not in the results folder"); continue
        c.add(f"exact mixed-integer front of {name}: {'minutes' if unit == 60 else 'hours'}", p, d["secs"] / unit, fmt,
              note="" if d.get("exact") else "the stored front is not marked exact")
    # ---- karate certificate: run on another machine, no stored time
    c.add("karate certificate: seconds of the one solve", "90", NOLOG,
          note="the solve was not part of a round; exact/karate/karate_onesolve.py repeats it and prints its run time")
    c.add("karate, walk of all Pareto values with Susp <= 11: minutes", "35", NOLOG,
          note="not part of a round; exact/karate/karate_low.py --full repeats it; its stored output has the values, not the time")
    # ---- exact three-objective programs: per-instance seconds stored with the answers
    for fn, lab in (("kp3_exact.json", "origin and ideal-point scalarisations"), ("kp3_exact11.json", "the two matched scalarisations")):
        try:
            with open(os.path.join(DATA, "kp3", fn)) as f: d = json.load(f)
        except FileNotFoundError: c.add(f"exact three-objective programs ({lab})", "88,400", "file not in the data folder"); continue
        rows = d["rows"]; kinds = list(rows[0]["answers"]); n = sum(len(r["answers"][k]) for r in rows for k in kinds)
        tot = sum(r["secs"] for r in rows) / 3600
        c.add(f"exact three-objective programs, {lab}: programs in the set", "88,400", f"{n:,}",
              note=f"{len(kinds)} scalarisations x {len(rows)} instances x {len(rows[0]['answers'][kinds[0]]):,} preferences")
        c.add(f"exact three-objective programs, {lab}: time on four cores", "about an hour", hours_word(tot / 4),
              note=f"sum of the stored seconds per instance: {tot:.2f} h; on four worker processes {tot / 4:.2f} h. "
                   "The number of processes is a setting of the run and is not stored")
    c.add("TSP13 exact fronts (Appendix F.3): seconds per instance", "13", NOLOG,
          note="the fronts were enumerated before round 6 and shipped with it; data/tsp/tsp13_fronts.json stores no run time")


if __name__ == "__main__":
    sys.exit(main())
