# Data: instances and exact fronts

Every file is JSON. "Regenerate" gives the command that recomputes the file with this repository's code; all of
them write where `--out` says and leave `data/` untouched. Objective values are stored as the solvers computed them
(float64), and the instances as they were drawn (float32 values written out in full).

## Graph hosts (`graph/`)

| File | Content | Origin and regeneration |
|---|---|---|
| `testset.json` | The 48 small test hosts G(N, ρ), N = 10–13, ρ = 0.5, 0.75, six per cell: adjacency matrix `A`, and for each detector (`lin` f(k) = k, `sq` k², `c3` C(k,3)) the exact front `fr` with supported flags | Exact, by enumerating every vertex partition. `python exact/partitions/make_testset.py --compare data/graph/testset.json` recomputes it (about 4 minutes on 4 cores) and reports that only the timing field differs |
| `hosts6.json` | Seven real networks as edge lists, vertices 0…N−1: five power grids (`case30`, `case39`, `case57`, `case118`, `case300`) and two social networks (`karate`, `lesmis`) | The grids are the branch tables of the MATPOWER cases of the same names (buses renumbered in the order of the bus table, parallel lines merged: 41, 46, 78, 179, 409 edges). `karate` is Zachary's karate club and `lesmis` the co-appearance network of *Les Misérables*, both as shipped with networkx (`karate_club_graph()`, `les_miserables_graph()`, unweighted). No script made this file |
| `hosts7.json` | `hosts6.json` plus ten random look-alikes, two per grid, with the grid's number of vertices and edges (`er_case30_0`, …) | `python src/graph/make_hosts7.py out.json` recomputes it byte for byte |
| `anchors7.json` | Per host, the anchor of the stealth axis: the best known PC at Susp = 0 (`pc_top`) | From the reference fronts of the real-network experiment. `PARTS=exact experiments/graph_real_networks/run.sh` recomputes all 17 and compares |

The reference fronts of the larger hosts are result files, not data: `results/graph_large_hosts/` (Table 7) and
`results/graph_real_networks/` (`grid_exact_*.json` exact or partial mixed-integer walks, `grid_ref_*.json` solver
fronts). `exact/karate/` holds the two exact pieces of the karate club's front.

## Complete host (`kn/`)

Saved outputs of the K_N scripts; see `kn/README.md`. The fronts themselves are recomputed by `exact/kn_dp.py`.

## Knapsack, two objectives (`kp/`)

Each file is a list of 40 instances: `X` (items: weight, value 1, value 2), the exact Pareto front `pareto`, and
`supported` (true for the points a weighted sum can return).

| File | Instances | Regeneration |
|---|---|---|
| `kp50_fronts.json` | 50 items, capacity 12.5: PMOCO's benchmark distribution (weights and values uniform on [0, 1]), drawn with a fixed seed | `python src/pmoco/pmoco_budget.py fronts --out kp50_fronts.json` |
| `kp100_fronts.json`, `kp200_fronts.json` | 100 and 200 items, capacity 25: the first 40 instances of the test sets shipped with NHDE (`testdata_kp_size100.pt`, `testdata_kp_size200.pt`) | `python exact/make_fronts8.py --data ext/NHDE/NHDE-P/MOKP/POMO/data/testdata_kp_size100.pt --n 100 --out kp100_fronts.json` (and 200); or `PARTS=exact experiments/knapsack_100_200/run.sh`, which also compares |
| `kp100c12.5_fronts.json`, `kp200c50_fronts.json` | The same instances with capacity 12.5 (100 items) and 50 (200 items), for the capacity test of Appendix G.1 | `exact/make_fronts9.py`; same `exact` part |

The fronts are exact (dynamic program with dominance pruning, `exact/kp_exact.py`). The instances with 100 and 200
items are NHDE's (MIT licence, `kp/NHDE_LICENSE`).

## TSP, two objectives (`tsp/`)

Each file is a list of instances: `X` (cities: two coordinates per objective), `pareto` (the exact front, both tour
lengths), `supported`.

| File | Instances | Regeneration |
|---|---|---|
| `tsp13_fronts.json` | 40 instances with 13 cities, coordinates uniform on [0, 1]⁴, fixed seed | `python src/tsp/pmoco_tsp.py fronts --out tsp13_fronts.json` (enumeration of all tours, `exact/tsp_exact.py`) |
| `tsp10_fronts.json`, `tsp11_fronts.json` | 20 instances each with 10 and 11 cities, for the top of Table 2 | `python theory_checks/benchmarks/tsp_small_fronts.py --out DIR` |

## Knapsack, three objectives (`kp3/`)

| File | Content | Regeneration |
|---|---|---|
| `kp3_exact.json` | 40 instances with 50 items and three values (`X`), capacity 12.5; 1,105 preferences `prefs` (a lattice of 105 and 1,000 random ones); per instance the LP bounds `U`, the exact single-objective optima `ideal`, the three exact pairwise fronts, and for every preference the exact Tchebycheff answer from the origin and from the ideal point (`answers`), whether it lies on the boundary of the front (`boundary`) and its value | `python exact/kp3_exact.py --inst 40 --workers 4 --out kp3_exact.json`, about an hour on 4 cores; or `PARTS=exact experiments/knapsack_three_objectives/run.sh` |
| `kp3_exact11.json` | For the same instances and preferences, the exact answers of the two further scalarisations of the matched design (`farS`, `idealR`) | `python exact/kp3_exact11.py --inst 40 --workers 4 --out kp3_exact11.json`; or `PARTS=exact experiments/matched_controls/run.sh` |

The instances and preferences are drawn with fixed seeds (stored in the file under `seeds`). The solver in this
repository has one guard more than the version that wrote `kp3_exact.json`; with it, 2 of the 88,400 answers come
out as another optimal point of the same Tchebycheff value (Appendix F.4 of the paper reports this). Every other
field is reproduced.

## Licence

Files made for the paper are under CC BY 4.0 (`LICENSE-DATA` in the repository root). Instances taken from other
sources keep their terms: NHDE's knapsack test instances (MIT, `kp/NHDE_LICENSE`), the MATPOWER cases (BSD
3-clause; the case data come from the public test systems named in the case files) and the two networkx data sets
(Zachary 1977; Knuth 1993).
