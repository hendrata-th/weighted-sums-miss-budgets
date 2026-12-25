"""Theorem 14 (the hypervolume constant; Section 4.3, proof in Appendix B.6), and the constants of Section 2.

Paper statements covered: Delta = zeta(2) - zeta(3) = 0.4428772; HV(front) = 3/5 + Delta/10;
HV(supported) = 17/16 - Delta; relative loss (88 Delta - 37)/(8 Delta + 48) = 0.038282...; total loss
11 Delta/10 - 37/80 = 0.0246649 (the "absolute loss of 0.0247" and "3.83% of HV(F)" of Section 2 and the
abstract); the scallop between B3 and B2 carries 17/1080, about 64% of the loss.

Symbolic part (sympy): on the k-th scallop, with q = k u^2 + (1 - ku)^2 parametrised by the small part b,
the integral of eta* and the loss (area between the supported staircase at (k/(k+1))^2 and the front), their
closed forms and the partial fractions used to sum them.
Numerical part (mpmath, 40 digits): the sums over k >= 2 against the closed forms in Delta.

Run:
    python theory_checks/complete_graph/thm14_hv_constant.py        (about 1 s; needs sympy and mpmath)
Expected output (lines 4 to 9):
    Delta = 0.442877163689
    loss (L)      : 0.02466488005749536617994471  vs 11D/10-37/80: -1.18e-41
    HV(supported) : 0.619622836311367848927323  vs 17/16-D: 0.0
    HV(front)     : 0.6442877163688632151072677  vs 3/5+D/10: -1.15e-41
    ratio         : 0.03828239997574995988727991  vs (88D-37)/(8D+48): -1.65e-41
    scallop k=2 (B3 to B2): 17/1080 = 0.0157407, share of the total loss 0.6382
"""
import sympy as sp, mpmath as mp
k, b = sp.symbols('k b', positive=True)

# per-scallop integrals, partial fractions, closed forms
a = (1 - b)/k; q = k*a**2 + b**2; t = k*a**3 + b**3; s = 1 - 2*q + t; dq = sp.diff(q, b)
eta_int = sp.factor(sp.integrate(-s*dq, (b, 0, 1/(k+1))))
loss_k = sp.factor(sp.integrate(-((k/(k+1))**2 - s)*dq, (b, 0, 1/(k+1))))
print("int eta* over scallop k:", eta_int, " matches:", sp.simplify(eta_int - (10*k**4 - 10*k**2 + k + 4)/(10*k**3*(k+1)**3)) == 0)
print("loss_k:", loss_k, " partial fractions match:",
      sp.simplify(loss_k - (sp.Rational(11,10)/(k+1) - sp.Rational(11,10)/k + sp.Rational(11,10)/k**2 - sp.Rational(2,5)/k**3 - sp.Rational(7,10)/(k+1)**3)) == 0,
      " k=2:", loss_k.subs(k, 2))
print("(2k+1)/(k(k+1)^3) partial fractions match:", sp.simplify((2*k+1)/(k*(k+1)**3) - (1/k - 1/(k+1) - 1/(k+1)**2 + 1/(k+1)**3)) == 0)
mp.mp.dps = 40
D = mp.zeta(2) - mp.zeta(3)
L = mp.nsum(sp.lambdify(k, loss_k, 'mpmath'), [2, mp.inf]); Hs = mp.nsum(lambda kk: (2*kk+1)/(kk*(kk+1)**3), [2, mp.inf]) + mp.mpf(7)/16
print("Delta =", mp.nstr(D, 12))
print("loss (L)      :", mp.nstr(L, 25), " vs 11D/10-37/80:", mp.nstr(L - (11*D/10 - mp.mpf(37)/80), 3))
print("HV(supported) :", mp.nstr(Hs, 25), " vs 17/16-D:", mp.nstr(Hs - (mp.mpf(17)/16 - D), 3))
print("HV(front)     :", mp.nstr(Hs + L, 25), " vs 3/5+D/10:", mp.nstr(Hs + L - (mp.mpf(3)/5 + D/10), 3))
print("ratio         :", mp.nstr(L/(Hs+L), 25), " vs (88D-37)/(8D+48):", mp.nstr(L/(Hs+L) - (88*D-37)/(8*D+48), 3))
l2 = loss_k.subs(k, 2)
print(f"scallop k=2 (B3 to B2): {l2} = {float(l2):.7f}, share of the total loss {mp.nstr(mp.mpf(l2.p)/l2.q/L, 4)}")
