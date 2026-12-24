"""Wall-clock and run times of the eleven experiment rounds: raw run logs -> results/summaries/timings.json.

The raw logs of the experiment rounds are NOT in this repository (they name the machine, its devices and its
folders). This script is how the run times quoted in the paper (Appendix F.7, "Compute") were taken from them, and
results/summaries/timings.json is its stored output: a small file with times, counts and job names only.
tables/text_appF7_compute.py compares the paper's numbers with that file. A reader without the raw logs cannot
re-run this script; it is here to document how timings.json was made.

What is read (nothing is written next to the logs), for each round:
  * the round's top-level log (the output of its run_all script):
      - the line that names the devices             -> how many GPUs the round used at a time (a count), how many
                                                       jobs it ran at a time, how many GPUs the machine showed;
      - the phase headers "[1/3] training: ..."     -> the phases;
      - the job lines "[ 7/60] ok  NAME  (0.6 min)" -> one job each: name, phase, run time (printed in minutes
                                                       with one decimal; stored in seconds), and whether the
                                                       line names a GPU;
      - "total time 17.1 min"                       -> the wall time of the round;
      - "start <date>" / "... done <date>" lines    -> wall-clock times, where a log has them (round 5 only; its
                                                       log has no job lines and no total-time line);
      - the time of the last write to the log       -> the end of the round (start = end - total time);
  * the per-job logs NAME.log in the round's log folder:
      - the time of the last write                  -> the end of the job (start = end - run time); not used for
                                                       the scoring step of rounds 10 and 11, whose log is written
                                                       when the step starts;
      - for training jobs, the last line with "step" and "secs"  -> steps done and seconds of the training loop.

Layout expected under --logs DIR (the layout of the original run folders):
    run.log, logs/                     round 1          run6A.log ... run11A.log, run6A/logs ... run11A/logs
    run2A.log, run2A/logs              round 2          scaled-run-5A/run5A.log, scaled-run-5A/logs    round 5
    run2A_long.log, run2A_long/logs    round 2, the five-times-longer run (started two minutes after round 2)
    run3A.log, run3A/logs              round 3          run4A.log, run4A/logs                          round 4

    python tables/summarise/extract_timings.py --logs DIR [--out FILE]
        (--out defaults to results/summaries/timings.json of this repository)

Two rounds that ran at the same time (round 2 and its longer run) are marked as overlapping, with the number of
GPUs they had in common. All times in the output are UTC. Device names, folders, user and host names are not copied.
"""
import argparse, datetime, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# round name (as under results/), top-level log, folder of the per-job logs: relative to --logs
LAYOUT = [("round01", "run.log", "logs"), ("round02", "run2A.log", "run2A/logs"),
          ("round02_long", "run2A_long.log", "run2A_long/logs"), ("round03", "run3A.log", "run3A/logs"),
          ("round04", "run4A.log", "run4A/logs"), ("round05", "scaled-run-5A/run5A.log", "scaled-run-5A/logs"),
          ("round06", "run6A.log", "run6A/logs"), ("round07", "run7A.log", "run7A/logs"),
          ("round08", "run8A.log", "run8A/logs"), ("round09", "run9A.log", "run9A/logs"),
          ("round10", "run10A.log", "run10A/logs"), ("round11", "run11A.log", "run11A/logs")]

JOB = re.compile(r"^\s+\[(?:(cpu|solver)\s+)?\s*(\d+)/(\d+)\]\s+(\S+)\s+(\S+)\s+\(([\d.]+) min(?:, ([^)]+))?\)\s*$")
PHASE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.*)$")
DEV = re.compile(r"\bcuda[:]\d+\b")              # a device token: the word, a colon, an index
DATE = re.compile(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) +(\w{3}) +(\d+) +(\d+):(\d+):(\d+) +(AM|PM) +([A-Z]{2,4}) +(\d{4})")
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
ZONES = {"UTC": 0, "GMT": 0, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7}

# kind of a job, from the start of its name (first match wins)
KINDS = [("train_", "training"), ("block_", "block search"), ("big_solve", "solver reference"),
         ("grid_solve", "solver reference"), ("grid_exact", "exact front (MIP)"), ("big_policy", "evaluation"),
         ("grid_policy", "evaluation"), ("kn", "evaluation"), ("ev", "evaluation"), ("pub", "published solver"),
         ("nsga", "NSGA-II"), ("summarise", "scoring")]


def kind_of(name):
    for prefix, kind in KINDS:
        if name.startswith(prefix): return kind
    return "driver step"


def iso(t):
    """Seconds since the epoch -> UTC, to the second."""
    return datetime.datetime.fromtimestamp(round(t), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def date_line(s):
    """The date printed by `date` in a log line -> seconds since the epoch, or None."""
    m = DATE.search(s)
    if not m: return None
    mon, day, hh, mm, ss, ap, zone, year = m.groups()
    if zone not in ZONES: raise SystemExit(f"time zone {zone} of a log line is not in the table ZONES")
    hh = int(hh) % 12 + (12 if ap == "PM" else 0)
    t = datetime.datetime(int(year), MONTHS[mon], int(day), hh, int(mm), int(ss), tzinfo=datetime.timezone.utc)
    return t.timestamp() - 3600 * ZONES[zone]


def clean(title):
    """A phase header without its '(logs in FOLDER)' / '(log FILE)' remark."""
    return re.sub(r"\s*\((?:logs in|log) [^)]*\)", "", title).strip()


def training_log(path):
    """Last logged step and its elapsed seconds in a training job's log (JSON lines), or (None, None)."""
    step = secs = None
    with open(path, errors="replace") as f:
        for line in f:
            if '"secs"' not in line or '"step"' not in line: continue
            try: d = json.loads(line)
            except ValueError: continue
            step, secs = d.get("step"), d.get("secs")
    return step, secs


def read_round(name, top, logdir):
    out = dict(round=name)
    with open(top, errors="replace") as f: lines = f.read().splitlines()
    end_log = os.path.getmtime(top)
    phases, jobs, seen, devs_jobs = [], [], set(), set()
    cur, total, dates = None, None, []
    for line in lines:
        if "gpus_at_a_time" not in out and re.search(r"\bdevices?\b", line) and DEV.search(line):
            out["gpus_at_a_time"] = len(set(DEV.findall(line))); out["_devs"] = set(DEV.findall(line))
            m = re.search(r"\((\d+) GPUs visible\)", line)
            if m: out["gpus_visible"] = int(m.group(1))
            m = re.search(r"(\d+) jobs at a time", line)
            if m: out["gpu_jobs_at_a_time"] = int(m.group(1))
            m = re.search(r"on the CPU, (\d+) jobs at a time", line)
            if m: out["cpu_jobs_at_a_time"] = int(m.group(1))
            m = re.search(r"one run at a time with (\d+) processes", line)
            if m: out["cpu_processes"] = int(m.group(1))
        m = PHASE.match(line)
        if m:
            cur = int(m.group(1)); phases.append(dict(phase=cur, title=clean(m.group(3)))); continue
        m = JOB.match(line)
        if m:
            queue, _, _, status, job, minutes, where = m.groups()
            if where: devs_jobs.update(DEV.findall(where))
            # jobs of a background CPU queue belong to the phase that started the queue: the first one
            ph = (1 if queue else cur)
            jobs.append(dict(name=job, kind=kind_of(job), phase=ph, status=status,
                             on=("gpu" if where and DEV.search(where) else "cpu" if (queue or where) else "not logged"),
                             seconds=round(60 * float(minutes))))
            seen.add(job); continue
        m = re.match(r"^total time ([\d.]+) min", line)
        if m: total = float(m.group(1))
        t = date_line(line)
        if t is not None: dates.append((re.sub(r"\s+\w{3} +\w{3} +\d+ .*$", "", line).strip(), t))
    # a log that names devices on some job lines ran the other jobs on the CPU
    if devs_jobs:
        for j in jobs:
            if j["on"] == "not logged": j["on"] = "cpu"
        out["gpus_in_job_lines"] = len(devs_jobs)
    # per-job logs: end of the job, and the training loop's own clock
    extra = []
    files = sorted(f for f in os.listdir(logdir) if f.endswith(".log")) if os.path.isdir(logdir) else []
    mt = {f[:-4]: os.path.getmtime(os.path.join(logdir, f)) for f in files}
    for j in jobs:
        if j["name"] in mt and j["kind"] != "scoring":      # the scoring step's log is written when the step starts
            j["end"] = iso(mt[j["name"]])
            j["_end"] = mt[j["name"]]
        if j["kind"] == "training" and j["name"] in mt:
            step, secs = training_log(os.path.join(logdir, j["name"] + ".log"))
            if step is not None: j["steps"], j["train_seconds"] = step, round(secs, 1)
    for nm in sorted(mt):                       # logs without a job line: all jobs of a log without job lines,
        if nm in seen: continue                 # and the driver's own steps (scoring, host generation)
        j = dict(name=nm, kind=kind_of(nm), phase=None, on="not logged", seconds=None, end=iso(mt[nm]), _end=mt[nm])
        if j["kind"] == "training":
            step, secs = training_log(os.path.join(logdir, nm + ".log"))
            if step is not None: j["steps"], j["train_seconds"] = step, round(secs, 1)
        extra.append(j)
    has_lines = bool(jobs)
    if not has_lines:
        jobs = [j for j in extra if j["kind"] != "driver step"]; extra = [j for j in extra if j["kind"] == "driver step"]
    # wall time of the round
    if total is not None:
        out["total_minutes_logged"] = total
        out["end"] = iso(end_log); out["start"] = iso(end_log - 60 * total)
        out["wall_seconds"] = round(60 * total); out["_span"] = (end_log - 60 * total, end_log)
        out["wall_time_from"] = "the log's 'total time' line; end = last write to the log, start = end - total time"
    elif dates:
        out["start"] = iso(dates[0][1]); out["end"] = iso(dates[-1][1])
        out["wall_seconds"] = round(dates[-1][1] - dates[0][1]); out["_span"] = (dates[0][1], dates[-1][1])
        out["wall_time_from"] = "the dates printed in the log's 'start' and 'done' lines"
        out["dated_lines"] = [dict(line=k, time=iso(t)) for k, t in dates]
        phases = [dict(phase=i + 1, title=re.sub(r"\s*done$", "", k) or "summary and archive", start=iso(dates[i][1]), end=iso(t))
                  for i, (k, t) in enumerate(dates[1:])]
    # phases: first start and last end of their jobs (start of a job = end of its log - its run time)
    for p in phases:
        if "start" in p: continue                  # dated in the log itself
        js = [j for j in jobs if j["phase"] == p["phase"]]
        p["jobs"] = len(js)
        ends = [j["_end"] for j in js if "_end" in j]
        starts = [j["_end"] - j["seconds"] for j in js if "_end" in j and j["seconds"] is not None]
        if starts: p["first_job_start"] = iso(min(starts))
        if ends: p["last_job_end"] = iso(max(ends))
    out["phases"] = phases
    out["jobs_from"] = ("the job lines of the top-level log" if has_lines else
                        "the per-job logs (the top-level log has no job lines: no run time per job, "
                        "only the end of each job and the training loops' clocks)")
    out["n_jobs"] = len(jobs)
    out["n_jobs_by_kind"] = {k: sum(j["kind"] == k for j in jobs) for k in sorted({j["kind"] for j in jobs})}
    out["n_jobs_on_gpu"] = sum(j["on"] == "gpu" for j in jobs)
    out["run_seconds_summed"] = sum(j["seconds"] for j in jobs) if has_lines else None
    for j in jobs + extra:
        j.pop("_end", None); j.pop("status", None)
        if j["phase"] is None: j.pop("phase")
        if j["seconds"] is None: j.pop("seconds")
    out["jobs"] = jobs
    out["other_logs"] = [dict(name=j["name"], end=j["end"]) for j in extra]
    return out


def dump(doc, path):
    """JSON with one job per line."""
    def block(v, ind):
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            pad = " " * (ind + 1)
            return "[\n" + ",\n".join(pad + json.dumps(x) for x in v) + "\n" + " " * ind + "]"
        return json.dumps(v)
    parts = []
    for k, v in doc.items():
        if k == "rounds":
            rs = []
            for r in v:
                rs.append("  {\n" + ",\n".join(f"   {json.dumps(kk)}: {block(vv, 3)}" for kk, vv in r.items()) + "\n  }")
            parts.append(' "rounds": [\n' + ",\n".join(rs) + "\n ]")
        else:
            parts.append(f" {json.dumps(k)}: {json.dumps(v, indent=2) if isinstance(v, dict) else json.dumps(v)}")
    with open(path, "w") as f: f.write("{\n" + ",\n".join(parts) + "\n}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True, help="folder that holds the raw logs of the rounds (not in the repository)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "summaries", "timings.json"))
    a = ap.parse_args()
    rounds = []
    for name, top, logdir in LAYOUT:
        top, logdir = os.path.join(a.logs, top), os.path.join(a.logs, logdir)
        if not os.path.isfile(top): print(f"{name}: no top-level log, skipped", file=sys.stderr); continue
        rounds.append(read_round(name, top, logdir))
    for r in rounds:                            # rounds that ran at the same time, and the GPUs they shared (a count)
        both = [dict(round=q["round"], gpus_in_common=len(r.get("_devs", set()) & q.get("_devs", set())))
                for q in rounds if q is not r and "_span" in r and "_span" in q
                and q["_span"][0] < r["_span"][1] and r["_span"][0] < q["_span"][1]]
        if both: r["ran_at_the_same_time_as"] = both
    for r in rounds:
        r.pop("_devs", None); r.pop("_span", None)
        r["jobs"] = r.pop("jobs"); r["other_logs"] = r.pop("other_logs")        # the long lists last
    doc = dict(
        about="Wall-clock and run times of the experiment rounds, taken from the raw run logs by "
              "tables/summarise/extract_timings.py. The raw logs are not in the repository; this file is the "
              "stored output. Read by tables/text_appF7_compute.py.",
        times="UTC",
        fields=dict(
            gpus_at_a_time="number of GPUs the round was given (devices named in the header of its log)",
            gpus_in_job_lines="number of different GPUs named in the job lines of the log",
            gpus_visible="number of GPUs the machine showed (printed by rounds 6 to 11)",
            total_minutes_logged="the log's 'total time' line",
            start_end="of a round: see wall_time_from; of a job: 'end' is the last write to the job's own log "
                      "(within seconds of the job's end), and its start is end - seconds; of a phase: first start "
                      "and last end of its jobs, or the dates printed in the log",
            seconds="run time of a job as printed in the top-level log (in minutes with one decimal, so a multiple of 6 seconds)",
            run_seconds_summed="sum of 'seconds' over the jobs of the round",
            ran_at_the_same_time_as="another round whose start-to-end interval overlaps this one's, and how many GPUs the two had in common",
            steps_train_seconds="last logged step of a training job and the training loop's elapsed seconds at that step",
            on="gpu: the job line names a GPU; cpu: it names none while other lines of the log do, or it is in a "
               "CPU queue; not logged: the log names no device per job",
            phase="number of the log's phase header '[i/n]' the job ran under; jobs of a background CPU queue "
                  "are given to the phase that started the queue (the first)",
            other_logs="logs of the driver's own steps (scoring, host generation): not jobs",
        ),
        rounds=rounds)
    dump(doc, a.out)
    for r in rounds:
        print(f"{r['round']:<13} {r.get('start', '?')} .. {r.get('end', '?')}  wall {r.get('wall_seconds', 0) / 60:6.1f} min  "
              f"GPUs {r.get('gpus_at_a_time', '?')}  jobs {r['n_jobs']}")
    print("wrote", os.path.relpath(a.out, ROOT) if a.out.startswith(ROOT) else a.out)


if __name__ == "__main__":
    main()
