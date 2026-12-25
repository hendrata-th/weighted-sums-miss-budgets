"""Remark 10 (depth versus width; Section 4.2, proof in Appendix B.4), symbolically.

In the limit, the scallop between B3 and B2 is parametrised by two equal parts x and one part 1 - 2x,
x in [1/3, 1/2]: q = 2x^2 + (1-2x)^2, eta = 1 - 2q + 2x^3 + (1-2x)^3. The script checks (sympy, exact):
  * the height above the chord B3-B2 is (1-2x)(3x-1)^2/3, largest at x = 4/9 where it equals 1/243;
  * the gap's rectangle (1/6 wide, 7/36 high) has area 7/216, and the hypervolume loss in this gap, the area
    between the supported staircase at height 4/9 and the front, is 17/1080, i.e. 17/35 (about 49%) of it;
  * the triangle between the staircase and the chord has area 7/432, so the area between the front and the
    chord is 7/432 - 17/1080 = 1/2160 (also obtained by integrating the height), and 17/1080 = 34 * 1/2160.

Run:
    python theory_checks/complete_graph/remark10_depth_vs_width.py        (about 1 s; needs sympy)
Expected output:
    height formula matches: True  max at x = 4/9: 1/243 = 0.4115% of S_max  (critical points in (1/3, 1/2): [4/9])
    rectangle 7/216, hypervolume loss in the gap 17/1080 = 17/35 = 48.6% of the rectangle
    triangle 7/432, area between front and chord 1/2160 (by integration: 1/2160), ratio loss / area = 34
"""
import sympy as sp
x = sp.symbols('x', positive=True)
R = sp.Rational

# the scallop between B3 and B2 and its height above the chord
qx = 2*x**2 + (1-2*x)**2; ex = 1 - 2*qx + 2*x**3 + (1-2*x)**3
chord = sp.Rational(4,9) + (sp.Rational(1,4) - sp.Rational(4,9))*(qx - sp.Rational(1,3))/(sp.Rational(1,2) - sp.Rational(1,3))
height = (1-2*x)*(3*x-1)**2/3
crit = [c for c in sp.solve(sp.diff(height, x), x) if R(1, 3) < c < R(1, 2)]
hmax = height.subs(x, sp.Rational(4,9))
print("height formula matches:", sp.simplify(ex - chord - height) == 0, " max at x = 4/9:", hmax,
      f"= {100*float(hmax):.4f}% of S_max", " (critical points in (1/3, 1/2):", str(crit) + ")")

# areas: rectangle of the gap, hypervolume loss in the gap, area between the front and the chord
dq = sp.diff(qx, x)
rect = (R(1, 2) - R(1, 3)) * (R(4, 9) - R(1, 4))
loss = sp.integrate((R(4, 9) - ex) * dq, (x, R(1, 3), R(1, 2)))          # staircase at 4/9 minus the front
tri = rect / 2
between = sp.integrate(height * dq, (x, R(1, 3), R(1, 2)))                # front minus chord
print(f"rectangle {rect}, hypervolume loss in the gap {loss} = {loss/rect} = {100*float(loss/rect):.1f}% of the rectangle")
print(f"triangle {tri}, area between front and chord {tri - loss} (by integration: {between}), ratio loss / area = {loss/(tri - loss)}")
