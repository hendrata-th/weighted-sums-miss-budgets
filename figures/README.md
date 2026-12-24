# Figures

| Figure | Script | Command (from the repository root) | Output |
|---|---|---|---|
| Figure 1 (exact front of K_200, the gap between B3 and B2, and its scallop) | `fig1_kn200_front_scallop.py` | `python figures/fig1_kn200_front_scallop.py 200 figures/kn200_front_scallop.pdf` | `kn200_front_scallop.pdf` |

Figure 1 is computed from scratch by the block-size dynamic program `exact/kn_dp.py` (about 2 s; needs numpy,
numba and matplotlib) and reads no result file. Without arguments the script uses N = 200 and writes
`kn200_front_scallop.pdf` into the current directory. It prints the numbers of the caption:

```
7013 points, 95.7% unsupported, regret 16.74%, height 0.57%
```

that is, 7,013 Pareto points, 96% unsupported, 16.7% of all pairs at the worst stealth budget, and a scallop
at most 0.6% of S_max high at N = 200 (the dotted limit curve peaks at 1/243 = 0.41%).
