"""Where things are in this repository.

Scripts under src/ and exact/ import this module first (the one-line bootstrap at the top of each script). It puts the
code folders that import from each other on sys.path and names the data and third-party folders:

    ROOT   the repository
    DATA   data/   exact fronts, instances, hosts
    EXT    ext/    third-party code fetched at fixed commits by src/fetch_third_party.sh (not redistributed here)
"""
import os, sys

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DATA = os.path.join(ROOT, "data")
EXT = os.environ.get("PAPER_EXT", os.path.join(ROOT, "ext"))
for _p in (os.path.join(ROOT, "exact"), os.path.join(SRC, "kp"), os.path.join(SRC, "graph"), os.path.join(EXT, "stealthsolve")):
    if _p not in sys.path: sys.path.append(_p)

# PMOCO's published checkpoints (Lin et al., 2022), inside the fetched clone
PMOCO_KP50 = os.path.join(EXT, "PMOCO", "MOKP", "POMO", "result", "saved_kp50_model", "checkpoint_mokp-200.pt")
PMOCO_TSP20 = os.path.join(EXT, "PMOCO", "MOTSP", "POMO", "result", "saved_TSP20_model", "checkpoint_motsp-200.pt")
