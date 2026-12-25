"""Numerical constants used inside the proofs of Appendices B.4 and C (complete host), recomputed.

This check was written for this repository. It re-evaluates, from the formulas printed in the paper, the
numbers that the proofs quote:
  * Appendix B.4, Step 3 (proof of Theorem 9): N^2/(2k) - N/2 <= PC(nb(k)) <= N^2/(2k) - N/2 + k/8 (checked
    for all 1 <= k <= N <= 400); N^2/12 - 3/8 > N^2/24 + N/8 from N = 5 on; N^2/12 - 3/8 >= N - 3 from N = 9 on.
  * Lemma 44 (Appendix C.2): N times the sum of the three regions,
        1/(2N)  +  4/N + 2/(sqrt(N)(N-2))  +  2/(N-2) + 3/(4(N-1)) + 4 k*/((N-1)(N-2)),   k* = ceil(sqrt(N)/2),
    is 8.767 at N = 16 and 8.964 at N = 17; with k* replaced by sqrt(N)/2 + 1 it is below 8.901 at N = 18 and
    nonincreasing from there on (checked to N = 100,000); so the total is at most 8.97/N for N >= 16.
  * Proof of Proposition 15: S/F < 0.9618; S - 9/N >= 1/2 exactly from N = 76 on; 2(9 + 60 S/F) <= 134.
  * Appendix C, notation: sum over k >= 2 of J_k = 3/4, with J_k = (2k^2 - 1)/(k^2 (k+1)^2).
  * Proof of Theorem 16(b): K, the largest k with 8(k-1)k(k+1)^2 < N - 2, is at least 9 exactly from
    N = 57,603 on; with K = 9, J_2 + 4 w_K = 0.2389 and 2(1/K + w_K) = 0.2445 (rounded up), and
    max(...) + 8/(N-2) < 1/4 - 1/N at N = 57,603 (the left side decreases and the right side increases in N).

Run:
    python theory_checks/complete_graph/appendix_proof_constants.py        (about 1 s; needs scipy)
Expected output: see expected_output/appendix_proof_constants.txt; every line ends with the paper's value
or with True.
"""
import math
from fractions import Fraction as Fr
from scipy.special import zeta

# ---- Appendix B.4, Step 3
def nb(N, k): q, r = divmod(N, k); return [q + 1] * r + [q] * (k - r)
ok = all(Fr(N * N, 2 * k) - Fr(N, 2) <= sum(math.comb(s, 2) for s in nb(N, k)) <= Fr(N * N, 2 * k) - Fr(N, 2) + Fr(k, 8)
         for N in range(1, 401) for k in range(1, N + 1))
print("B.4 Step 3: N^2/(2k) - N/2 <= PC(nb(k)) <= N^2/(2k) - N/2 + k/8 for all 1 <= k <= N <= 400:", ok)
a = [N for N in range(1, 2001) if Fr(N * N, 12) - Fr(3, 8) > Fr(N * N, 24) + Fr(N, 8)]
b = [N for N in range(4, 2001) if Fr(N * N, 12) - Fr(3, 8) >= N - 3]
print(f"B.4 Step 3: N^2/12 - 3/8 > N^2/24 + N/8 holds exactly for N >= {a[0]} (to 2000): {a == list(range(a[0], 2001))}  (paper: N >= 5)")
print(f"B.4 Step 3: N^2/12 - 3/8 >= N - 3 holds, among N >= 4, exactly for N >= {b[0]} (to 2000): {b == list(range(b[0], 2001))}  (paper: N >= 9)")

# ---- Lemma 44: N * (region i + region ii + region iii)
def total(N, kstar):
    return N * (1 / (2 * N) + 4 / N + 2 / (math.sqrt(N) * (N - 2)) + 2 / (N - 2) + 3 / (4 * (N - 1)) + 4 * kstar / ((N - 1) * (N - 2)))
t16 = total(16, math.ceil(math.sqrt(16) / 2)); t17 = total(17, math.ceil(math.sqrt(17) / 2))
relaxed = [total(N, math.sqrt(N) / 2 + 1) for N in range(18, 100001)]
print(f"Lemma 44: N * bound = {t16:.4f} at N = 16 (paper: 8.767), {t17:.4f} at N = 17 (paper: 8.964)")
print(f"Lemma 44: relaxed bound at N = 18: {relaxed[0]:.4f} (paper: less than 8.901); nonincreasing for 18 <= N <= 100000: "
      f"{all(x >= y for x, y in zip(relaxed, relaxed[1:]))}; largest of the three: {max(t16, t17, relaxed[0]):.4f} <= 8.97: {max(t16, t17, relaxed[0]) <= 8.97}")

# ---- proof of Proposition 15
Delta = zeta(2.0) - zeta(3.0); F = 3 / 5 + Delta / 10; S = 17 / 16 - Delta
N0 = min(N for N in range(16, 1000) if S - 9 / N >= 0.5)
print(f"Proposition 15: S/F = {S / F:.6f} < 0.9618: {S / F < 0.9618};  S - 9/N >= 1/2 first at N = {N0} (paper: 76);  "
      f"2(9 + 60 S/F) = {2 * (9 + 60 * S / F):.2f} <= 134: {2 * (9 + 60 * S / F) <= 134}")

# ---- Appendix C notation and proof of Theorem 16(b)
J = lambda k: Fr(2 * k * k - 1, k * k * (k + 1) ** 2); w = lambda k: Fr(1, k * (k + 1))
print(f"sum of J_k for 2 <= k <= 10^5: {float(sum(J(k) for k in range(2, 100001))):.6f} (telescopes to (K/(K+1))^2 - 1/4 -> 3/4)")
def K_of(N): return max(k for k in range(2, 200) if 8 * (k - 1) * k * (k + 1) ** 2 < N - 2)
print(f"Theorem 16(b): K >= 9 first at N = {min(N for N in range(50000, 60000) if K_of(N) >= 9):,} (paper: 57,603)")
A, B = J(2) + 4 * w(9), 2 * (Fr(1, 9) + w(9)); N = 57603
print(f"Theorem 16(b): J_2 + 4 w_9 = {A} = {float(A):.5f} (paper: 0.2389), 2(1/9 + w_9) = {B} = {float(B):.5f} (paper: 0.2445);  "
      f"max + 8/(N-2) = {float(max(A, B) + Fr(8, N - 2)):.5f} < 1/4 - 1/N = {float(Fr(1, 4) - Fr(1, N)):.5f} at N = {N:,}: {max(A, B) + Fr(8, N - 2) < Fr(1, 4) - Fr(1, N)}")
