"""Section 7.3, the sentences on the matched control (two objectives, PMOCO's KP50 benchmark):

  "Moving the reference point raises greedy unsupported recall from 7.2% to 13.6% with PMOCO's loss and from 7.0% to
   13.0% with ours, and every ideal-point seed scores above every origin seed. Rescaling and augmentation alone change
   it by less than a point. In the sel view both ideal-point losses beat the sweep on 5 of 5 seeds, by about 3.6 points
   in r1, while both origin losses stay level with it (3 and 2 of 5)."

30k-step fine-tunes of the published model, means over 5 seeds. The full table is in Appendix F.5
(tableF5_two_objectives.py).

Reads: results/matched_controls/round11/ev11m2_t30000.json (see _mc2.py for the fields).
Run:   python tables/text_sec7_3_matched_controls.py
"""
import sys
from _check import Check
from _kp3 import add, claim
from _mc2 import arms, mean

c = Check("Section 7.3: matched control, two objectives (30k steps)")
sweep, pub, rows = arms(30000)
g = {loss: rows[loss, "greedy"] for loss in ("tch", "tchS", "tchU", "tchI")}
add(c, "greedy uns. recall, PMOCO's loss: origin to ideal point", "from 7.2% to 13.6%", (mean(g["tch"], "uns"), mean(g["tchU"], "uns")), 1, "%", 100, sep="% to ", prefix="from ")
add(c, "greedy uns. recall, our loss: origin to ideal point", "from 7.0% to 13.0%", (mean(g["tchS"], "uns"), mean(g["tchI"], "uns")), 1, "%", 100, sep="% to ", prefix="from ")
claim(c, "seeds", "every ideal-point seed scores above every origin seed", min(g["tchU"]["uns"] + g["tchI"]["uns"]) > max(g["tch"]["uns"] + g["tchS"]["uns"]))
d0 = 100 * abs(mean(g["tchS"], "uns") - mean(g["tch"], "uns")); d1 = 100 * abs(mean(g["tchI"], "uns") - mean(g["tchU"], "uns"))
claim(c, "rescaling and augmentation alone change it by", "less than a point", max(d0, d1) < 1,
      note=f"{d0:.2f} points from the origin, {d1:.2f} from the ideal point")
c.add("sel, seeds beating the sweep: both ideal-point losses", "5 of 5 / 5 of 5",
      " / ".join(f"{rows[m, 'sel']['beats']} of {len(rows[m, 'sel']['uns'])}" for m in ("tchU", "tchI")))
add(c, "sel, r1 below the sweep's: PMOCO's loss from the ideal point (points)", "3.6", sweep["r1"] - mean(rows["tchU", "sel"], "r1"), 1,
    note="the paper says 'about 3.6' for both ideal-point losses")
add(c, "sel, r1 below the sweep's: our loss from the ideal point (points)", "3.6", sweep["r1"] - mean(rows["tchI", "sel"], "r1"), 1)
c.add("sel, seeds beating the sweep: origin losses (PMOCO's, ours)", "3 and 2 of 5",
      f"{rows['tch', 'sel']['beats']} and {rows['tchS', 'sel']['beats']} of {len(rows['tch', 'sel']['uns'])}")
sys.exit(c.done())
