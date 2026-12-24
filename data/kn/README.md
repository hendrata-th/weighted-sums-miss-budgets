# Complete host K_N: stored results of the exact computations

Small JSON files, each the saved output of a script in this repository. All are for the attack problem of
Section 3 on K_N; PC and Susp are raw integers unless stated.

| File | Produced by | Content |
|---|---|---|
| `kn_dp_stats.json` | `python theory_checks/complete_graph/kn_front_counts.py --out kn_dp_stats.json` | f(k) = k, N = 10 … 1000: number of Pareto points `n`, supported `n_sup`, extreme `n_ext`, unsupported `n_uns`, unsupported share, relative hypervolume loss of the supported set (reference point (C(N,2)+1, S_max+1)). N = 1000: 158,546 / 1,500 / 81 / 99.05% (Section 4.1, Table 2). |
| `ws_gap.json` | `python theory_checks/complete_graph/generous_sweep_regret.py 20,40,200,300,500,1000 --out ws_gap.json` | f(k) = k: per-budget regret of the generous sweep, mean over the Pareto budgets and worst case, in both directions, with the normalised position of the worst budget. N = 200: worst 16.7% / 19.3%, Pareto mean 2.28% / 3.09% (Table 6, oracle row). |
| `kn_notch.json` | `python exact/partitions/kn_frontier.py 56 --out kn_notch.json` | f(k) = k (`lin`), k² (`sq`), C(k,3) (`c3`), N = 6 … 56, by enumeration of integer partitions: Pareto points, unsupported points, hypervolume loss of the supported set. Used by `exact/partitions/check_dp_vs_enumeration.py`. |
| `kn_supported_shape.json` | `python exact/partitions/kn_supported_shape.py 40 --out kn_supported_shape.json` | Largest number of distinct block sizes among the supported partitions, by detector and N. |

The exact fronts themselves are not stored: `exact/kn_dp.py` recomputes the front of K_200 in a fraction of a
second and that of K_1000 in one to three minutes (4 GB of memory).
