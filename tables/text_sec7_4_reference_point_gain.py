"""Section 7.4, the matched losses at three objectives: how much of tchI's gain is the reference point.

  "Moved to the LP-estimated ideal point, PMOCO's own loss, with no rescaling and no augmentation, answers 30.1% of
   preferences with an interior point, against 3.6% from the origin; our loss answers 27.8%, against 5.5% from the
   origin. Every ideal-point seed scores above every origin seed. Rescaling and augmentation add about 2 points from
   the origin and take about 2 away from the ideal point, while moving the reference point adds 22.3 points to our
   loss and 26.5 to PMOCO's."

The quantity is the greedy interior-answer share at 30k steps: the share of the 1,000 random preferences answered by a
Pareto-optimal point off the boundary of the front, mean over the 40 instances and the 3 seeds. The differences were
computed after the run from the summary; to three decimals the four shares are 3.639% (tch: PMOCO's loss, origin),
30.095% (tchU: PMOCO's loss, LP ideal), 5.539% (tchS: our loss, origin) and 27.813% (tchI), so the reference point adds
26.46 and 22.27 points. The script prints these as well.

Reads: results/summaries/round11_summary11.json (part3 / by_mode_final / <loss> / greedy / ihit_rand, and
       seeds_greedy_ihit), which tables/summarise/summarise11.py regenerates from results/matched_controls/round11/.
Run:   python tables/text_sec7_4_reference_point_gain.py
"""
import sys
from _check import Check
from _kp3 import summary, add, claim

c = Check("Section 7.4: interior-answer share of the matched losses (greedy, 30k steps, three objectives)")
A = summary("round11_summary11.json")["part3"]["by_mode_final"]
s = {m: A[m]["greedy"]["ihit_rand"] for m in ("tch", "tchU", "tchS", "tchI")}
seeds = {m: A[m]["seeds_greedy_ihit"] for m in s}
add(c, "PMOCO's loss from the LP-estimated ideal point (tchU)", "30.1%", s["tchU"], 1, "%", 100)
add(c, "PMOCO's loss from the origin (tch)", "3.6%", s["tch"], 1, "%", 100)
add(c, "our loss from the LP-estimated ideal point (tchI)", "27.8%", s["tchI"], 1, "%", 100)
add(c, "our loss from the origin (tchS)", "5.5%", s["tchS"], 1, "%", 100)
claim(c, "seeds", "Every ideal-point seed scores above every origin seed", min(seeds["tchU"] + seeds["tchI"]) > max(seeds["tch"] + seeds["tchS"]))
add(c, "rescaling and augmentation, from the origin (points, tchS - tch)", "2", s["tchS"] - s["tch"], 0, "", 100, note="the paper says 'about 2'")
add(c, "rescaling and augmentation, from the ideal point (points, tchU - tchI)", "2", s["tchU"] - s["tchI"], 0, "", 100, note="the paper says 'about 2' taken away")
add(c, "moving the reference point adds, our loss (points)", "22.3", s["tchI"] - s["tchS"], 1, "", 100)
add(c, "moving the reference point adds, PMOCO's loss (points)", "26.5", s["tchU"] - s["tch"], 1, "", 100)
# the values with more digits, as computed after the run
add(c, "three decimals: tch, tchU, tchS, tchI", "3.639% / 30.095% / 5.539% / 27.813%", tuple(s[m] for m in ("tch", "tchU", "tchS", "tchI")), 3, "%", 100, sep="% / ",
    note="not printed in the paper; computed after the run")
add(c, "two decimals: gain of PMOCO's loss, of ours (points)", "+26.46 / +22.27", (s["tchU"] - s["tch"], s["tchI"] - s["tchS"]), 2, "", 100, sep=" / +", prefix="+",
    note="not printed in the paper; computed after the run")
sys.exit(c.done())
