"""Appendix F.5, the paragraph below the table 'Two objectives', and the sentence of Section 7.7 on the same experiment.

  F.5      "every ideal-point seed (11.5-14.1%) scores above every origin seed (6.5-7.8%)"; "Rescaling and augmentation
           change it by 0.2 and 0.6 points"; "Hypervolume ratios ...: 0.954 and 0.953 from the origin, 0.971 and 0.973
           from the ideal point"; "In the sel view both ideal-point losses beat it on 5 of 5 seeds. The origin losses
           beat it on 3 and 2 of 5 seeds; on average they are level with it in r1 and ahead in r2"; "Keeping the
           archive, all four beat it on 5 of 5 seeds, with unsupported recall 21-22% from the origin and 30% from the
           ideal point"
  Sec 7.7  "neither ideal-point loss beat the sweep on most seeds in PMOCO's greedy protocol (1 of 5 each ...),
           although both did on 5 of 5 in the sel view"

All numbers are for the 30k-step checkpoints, greedy view unless a view is named; means over 5 seeds.

Reads: results/matched_controls/round11/ev11m2_t30000.json (see _mc2.py for the fields).
Run:   python tables/text_appF5_two_objectives.py
"""
import sys
from _check import Check
from _kp3 import add, claim
from _mc2 import arms, mean

c = Check("Appendix F.5, text below the table 'Two objectives' (30k steps)")
sweep, pub, rows = arms(30000)
g = {loss: rows[loss, "greedy"] for loss in ("tch", "tchS", "tchU", "tchI")}

ideal = g["tchU"]["uns"] + g["tchI"]["uns"]; origin = g["tch"]["uns"] + g["tchS"]["uns"]
add(c, "greedy uns. recall, ideal-point seeds, range", "11.5–14.1%", (min(ideal), max(ideal)), 1, "%", 100, sep="–")
add(c, "greedy uns. recall, origin seeds, range", "6.5–7.8%", (min(origin), max(origin)), 1, "%", 100, sep="–")
claim(c, "seeds", "every ideal-point seed scores above every origin seed", min(ideal) > max(origin))
ratios = (mean(g["tchU"], "uns") / mean(g["tch"], "uns"), mean(g["tchI"], "uns") / mean(g["tchS"], "uns"))
claim(c, "moving the reference point: greedy uns. recall, both losses", "roughly doubles", all(1.75 <= x <= 2.25 for x in ratios),
      note=f"multiplied by {ratios[0]:.2f} (PMOCO's loss) and {ratios[1]:.2f} (ours)")
add(c, "rescaling and augmentation change it by, from the origin (points)", "0.2", abs(mean(g["tchS"], "uns") - mean(g["tch"], "uns")), 1, "", 100)
add(c, "... from the ideal point (points)", "0.6", abs(mean(g["tchI"], "uns") - mean(g["tchU"], "uns")), 1, "", 100)
add(c, "greedy HV ratio, origin: PMOCO's, ours", "0.954 and 0.953", (mean(g["tch"], "hv"), mean(g["tchS"], "hv")), 3, sep=" and ")
add(c, "greedy HV ratio, ideal point: PMOCO's, ours", "0.971 and 0.973", (mean(g["tchU"], "hv"), mean(g["tchI"], "hv")), 3, sep=" and ")
c.add("greedy, seeds beating the sweep: PMOCO's / ours from the ideal point (Sec 7.7: '1 of 5 each')", "1 of 5 / 1 of 5",
      " / ".join(f"{g[m]['beats']} of {len(g[m]['uns'])}" for m in ("tchU", "tchI")))
c.add("sel, seeds beating the sweep: both ideal-point losses", "5 of 5 / 5 of 5",
      " / ".join(f"{rows[m, 'sel']['beats']} of {len(rows[m, 'sel']['uns'])}" for m in ("tchU", "tchI")))
c.add("sel, seeds beating the sweep: origin losses (PMOCO's, ours)", "3 and 2 of 5",
      f"{rows['tch', 'sel']['beats']} and {rows['tchS', 'sel']['beats']} of {len(rows['tch', 'sel']['uns'])}")
# 'level with it in r1 and ahead in r2': the origin losses' mean regrets in the sel view minus the sweep's
for m, name in (("tch", "PMOCO's"), ("tchS", "ours")):
    d1 = mean(rows[m, "sel"], "r1") - sweep["r1"]; d2 = mean(rows[m, "sel"], "r2") - sweep["r2"]
    claim(c, f"sel, {name} from the origin, against the sweep", "level with it in r1 and ahead in r2", abs(d1) < 0.5 and d2 < 0,
          note=f"r1 minus the sweep's {d1:+.2f}, r2 minus the sweep's {d2:+.2f} points")
c.add("archive, seeds beating the sweep, all four losses", "5 of 5",
      " / ".join(sorted({f"{rows[m, 'arch']['beats']} of {len(rows[m, 'arch']['uns'])}" for m in g})))
ao = (mean(rows["tch", "arch"], "uns"), mean(rows["tchS", "arch"], "uns"))
add(c, "archive uns. recall from the origin (PMOCO's, ours), as a range", "21–22%", (min(ao), max(ao)), 0, "%", 100, sep="–")
ai = (mean(rows["tchU", "arch"], "uns"), mean(rows["tchI", "arch"], "uns"))
add(c, "archive uns. recall from the ideal point, PMOCO's loss", "30%", ai[0], 0, "%", 100)
add(c, "archive uns. recall from the ideal point, our loss", "30%", ai[1], 0, "%", 100)
sys.exit(c.done())
