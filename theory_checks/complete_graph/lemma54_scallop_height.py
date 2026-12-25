"""Lemma 54 (the k-th scallop; Appendix D.4) and the heights quoted in Remark 10 and after Lemma 54.

On gap k of the limit curve g = eta*, between beta_{k+1} = (1/(k+1), (k/(k+1))^2) and beta_k, parametrise by
the large part u in [1/(k+1), 1/k] (k parts u, one part v = 1 - ku), and let l_k be the chord. Symbolic
checks (sympy):
  * for general k:  g - l_k = (k-1)/(k+1) (1 - k u) ((k+1) u - 1)^2
    (with x = (k+1)u - 1 this is (k-1) x^2 (1 - kx) / (k+1)^2, the identity of Lemma 54);
  * for k = 2..10: the ratio (g - l_k) / Pi_k with Pi_k(q) = (q - 1/(k+1)) (1/k - q), its minimum over the
    gap, which is (k-1)/2, and the scallop height max(g - l_k) = 4(k-1) / (27 k^2 (k+1)^2):
    1/243, 1/486, 1/900, 4/6075 for k = 2..5.

Run:
    python theory_checks/complete_graph/lemma54_scallop_height.py        (about 1 s; needs sympy)
Expected output (first two lines):
    identity holds for general k: True
    k=2: ratio = 1/(6*u - 1), min 1/2 (= (k-1)/2? True), scallop height 1/243
"""
import sympy as sp
u, k = sp.symbols('u k', positive=True)
def parts(k):
    v = 1 - k*u; q = k*u**2 + v**2; g = 1 - 2*q + k*u**3 + v**3
    q1, q2 = 1/(k+1), 1/k; g1, g2 = (k/(k+1))**2, ((k-1)/k)**2
    l = g1 + (g2 - g1)/(q2 - q1)*(q - q1); return q, g, l, q1, q2
q, g, l, q1, q2 = parts(k)
claim = (k-1)/(k+1)*(1 - k*u)*((k+1)*u - 1)**2
print("identity holds for general k:", sp.simplify(g - l - claim) == 0)
for kk in range(2, 11):
    q, g, l, q1, q2 = [sp.sympify(x).subs(k, kk) for x in parts(k)]
    r = sp.simplify((g - l)/((q - q1)*(q2 - q)))
    lo, hi = sp.Rational(1, kk+1), sp.Rational(1, kk)
    crit = [c for c in sp.solve(sp.diff(r, u), u) if c.is_real and lo < c < hi]
    vals = [sp.nsimplify(r.subs(u, x)) for x in [lo, hi] + crit]
    d = sp.simplify(g - l); cm = [c for c in sp.solve(sp.diff(d, u), u) if c.is_real and lo < c < hi]
    print(f"k={kk}: ratio = {sp.factor(r)}, min {min(vals)} (= (k-1)/2? {min(vals) == sp.Rational(kk-1, 2)}), scallop height {sp.nsimplify(d.subs(u, cm[0]))}")
