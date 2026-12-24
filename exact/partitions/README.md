# Exact fronts by partition enumeration

Two enumerations, both exact, both small. By Lemma 6 an attack can be replaced by a vertex partition (red =
host edges between different blocks), so the front of a host is found by going through its partitions.

| File | What it does | Command (from the repository root) | Runtime |
|---|---|---|---|
| `set_partitions.py` | Enumerates every set partition of the vertices of a small host (restricted growth strings) and returns the least suspicion at every value of PC. Any host, any detector f. Practical up to N = 13. | `python exact/partitions/set_partitions.py` (self-test on K_8) | 2 s |
| `make_testset.py` | Generator of the 48 small test hosts G(N, p), N = 10–13, p = 0.5, 0.75, six per cell, with exact fronts and exact supported flags for f(k) = k, k² and C(k,3). This is how `data/graph/testset.json` was made (Section 7.2; Table 2, top row; Appendix F.6). | `python exact/partitions/make_testset.py --workers 4 --out testset.json --compare data/graph/testset.json` | 4 min with 4 workers |
| `kn_frontier.py` | Exact front of the complete host K_N for f(k) = k, k², C(k,3) by enumerating integer partitions of N (on K_N only the block sizes matter). N up to 56. | `python exact/partitions/kn_frontier.py [N_max] [--out file.json]` | 35 s (N_max = 56) |
| `kn_supported_shape.py` | Number of distinct block sizes used by the supported partitions of K_N (2 for f(k) = k, as Theorem 8 requires). | `python exact/partitions/kn_supported_shape.py [N_max] [--out file.json]` | 5 s (N_max = 40) |
| `check_dp_vs_enumeration.py` | Cross-check: the block-size dynamic program `exact/kn_dp.py` gives the same fronts and the same supported flags as the integer-partition enumeration (N = 6..30 directly, and N up to 56 against `data/kn/kn_notch.json`). | `python exact/partitions/check_dp_vs_enumeration.py [N_max]` | 2 s |

All scripts run from any directory and write a file only where `--out` says (default for `make_testset.py`:
`testset.json` in the current directory). They need numpy; `set_partitions.py`, `make_testset.py` and
`check_dp_vs_enumeration.py` also need numba. `make_testset.py` and the K_N scripts import
`src/graph/common.py` (Pareto filter, exact rational test for supported points, hypervolume).

Expected output:

- `make_testset.py` with its defaults prints
  ```
  lin pareto points 1390 unsupported 524 (38%)
  sq pareto points 1447 unsupported 541 (37%)
  c3 pareto points 917 unsupported 217 (24%)
  ```
  then the longest time for one host and detector, and, with `--compare data/graph/testset.json`,
  `identical to testset.json apart from the timing field: True`. The regenerated file differs from
  `data/graph/testset.json` only in the field `secs` (run time of each enumeration): hosts, Pareto points and
  supported flags are identical. The 38% and 37% are the unsupported shares quoted in Table 2 (top row) and
  Appendix G.
- `kn_frontier.py 56 --out x.json` and `kn_supported_shape.py 40 --out y.json` reproduce
  `data/kn/kn_notch.json` and `data/kn/kn_supported_shape.json` byte for byte.
- `check_dp_vs_enumeration.py` prints
  ```
  N = 6..30: fronts identical: True, supported flags identical: True
  kn_notch.json (f = k, 18 sizes up to N = 56): counts identical: True, largest difference in hypervolume loss: 0.0e+00
  ```

`set_partitions.py` holds four functions of the public solver stealthsolve (detector table and enumeration),
copied unchanged so that the generator runs without it.
