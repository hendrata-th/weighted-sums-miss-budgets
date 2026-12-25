# Re-run made while assembling this repository

`nsga8_tsp13_p100g400.json`: NSGA-II on the 40 TSP13 instances, population 100, 400 generations (40,000 evaluations),
the row "NSGA-II, 40,000 evaluations" of Table 3 for TSP13.

The result file behind that row was not among the files of the experiment batches, so the row was run again with the
script of this repository, unchanged:

    python src/baselines/nsga8.py --problem tsp --inst 40 --pop 100 --gen 400 --procs 4 --out nsga8_tsp13_p100g400.json

The run is deterministic (seed = instance index); two runs gave identical answers. It reproduces the table's
unsupported recall (95.5%) and hypervolume ratio (1.000); the worst regret comes out as 0.9 / 1.1 (0.946 / 1.054),
where the table prints 1.0 / 1.1. `tables/table03_published_kp50_tsp13.py` reports that difference.
