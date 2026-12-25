"""Theorem 14 by direct numerical integration (Section 4.3), and the height 1/243 of Remark 10.

Independent of the closed forms: each scallop k = 2..3999 of the limit curve is tabulated from its
parametrisation (parts (a x k, b), k a + b = 1, 0 <= b <= a; q = sum x^2, eta = 1 - 2q + sum x^3) and
integrated by the trapezoid rule; on [1/2, 1] the front is the line (1 - q)/2. The script prints the largest
height of the first scallop above its chord (1/243 = 0.004115...) and the relative hypervolume loss of the
supported staircase, to compare with (88 Delta - 37)/(8 Delta + 48) = 0.0382824 (the scallops k >= 4000,
which are left out, account for the difference in the eighth decimal).

Run:
    python theory_checks/complete_graph/thm14_numerical_integration.py        (about 2 s; needs scipy)
Expected output:
    k=2 scallop: q from 0.33333333333333337 to 0.5  max height above chord 0.004115226329732602  concave: True
    HV loss limit (supported staircase vs front): 0.03828240368501469
"""
import numpy as np
from scipy.integrate import quad
# scallop k: parts (a x k, b), k*a + b = 1, 0 <= b <= a; q = sum x^2, t = sum x^3, s = Susp/Smax -> 1 - 2q + t
def scallop(k, n=20001):
    b = np.linspace(0, 1/(k+1), n); a = (1 - b)/k
    q = k*a**2 + b**2; t = k*a**3 + b**3; return q, 1 - 2*q + t
hv_all = 0.0; loss = 0.0
# q in [1/2, 1]: line s = (1 - q)/2
hv_all += quad(lambda q: 1 - (1 - q)/2, 0.5, 1)[0]
for k in range(2, 4000):
    q, s = scallop(k); o = np.argsort(q); q, s = q[o], s[o]
    hv_all += np.trapezoid(1 - s, q)
    loss += np.trapezoid((k/(k+1))**2 - s, q)
    if k == 2:
        lin = s[0] + (s[-1] - s[0]) * (q - q[0]) / (q[-1] - q[0])
        print("k=2 scallop: q from", q[0], "to", q[-1], " max height above chord", (s - lin).max(), " concave:", np.all(np.diff(s, 2) <= 1e-12))
print("HV loss limit (supported staircase vs front):", loss / hv_all)
