"""Lemma 50 (a spectral comparison of suspicion; Appendix D.2), with spot checks of Lemma 39 and Lemma 54.

This check concerns hosts close to rho * K_N (Section 5, Theorem 17), not K_N itself; it is kept here because
it uses the same limit curve.
  * Lemma 50: for a host with adjacency matrix A and M = A - rho*J, every partition P satisfies
        |Susp(R_P) - rho^2 Susp_K(P)| <= E_N = 2 rho ||M|| N^2 + 2 ||M||^2 N + N^2/2.
    On four random hosts G(N, rho) with N = 9, 10 the script enumerates every set partition and prints the
    largest deviation next to E_N, and |S_max - rho^2 S_K| (which must also be at most E_N).
  * Lemma 39: the slope of the limit curve g = eta* lies in [-2, -1/2] (finite differences on gaps k < 200).
  * Lemma 54 for k = 2: g - l_2 = (q - 1/3)(1/2 - u) on the first scallop, and the lower bound
    (1/2)(q - 1/3)(1/2 - q), at five values of u.

Run:
    python theory_checks/complete_graph/lemma50_spectral_comparison.py        (about 2 s)
Expected output (first line and the slope line):
    N=9 rho=0.5 parts=21147 ||M||=2.68 max|Susp-rho2SuspK|=27.5 EN=387.2 |Smax-rho2SK|=15.0
    slope range of g: [-1.9925, -0.5000]
"""
import numpy as np, itertools, math
rng=np.random.default_rng(1)
def partitions(n):
    # restricted growth strings
    a=[0]*n
    def rec(i,m):
        if i==n: yield list(a); return
        for c in range(m+1):
            a[i]=c; yield from rec(i+1,max(m,c+1) if c==m else m)
    yield from rec(1,1) if n>0 else iter([[]])
def check(N,rho):
    A=(rng.random((N,N))<rho).astype(float); A=np.triu(A,1); A=A+A.T
    M=A-rho*np.ones((N,N)); nM=np.linalg.norm(M,2)
    EN=2*rho*nM*N**2+2*nM**2*N+0.5*N**2
    SK=N*math.comb(N-1,2); Smax=sum(math.comb(int(d),2) for d in A.sum(1))
    worst=0; worst_ratio=0; cnt=0
    for lab in partitions(N):
        lab=np.array(lab); cross=(lab[:,None]!=lab[None,:])
        d=(A*cross).sum(1); susp=sum(math.comb(int(x),2) for x in d)
        s=np.bincount(lab)[lab]; suspK=sum(math.comb(int(N-x),2) for x in s)
        dev=abs(susp-rho**2*suspK); worst=max(worst,dev); cnt+=1
    return N,rho,cnt,nM,worst,EN,abs(Smax-rho**2*SK)
for N,rho in [(9,0.5),(9,0.8),(10,0.3),(10,0.6)]:
    print("N=%d rho=%.1f parts=%d ||M||=%.2f max|Susp-rho2SuspK|=%.1f EN=%.1f |Smax-rho2SK|=%.1f"%check(N,rho))
# slope of g
def g_of_u(k,u):
    v=1-k*u; q=k*u*u+v*v; h=k*u**3+v**3; return q,1-2*q+h
qs=[];gs=[]
for k in range(1,200):
    for u in np.linspace(1/(k+1),1/k,400):
        q,g=g_of_u(k,u); qs.append(q); gs.append(g)
o=np.argsort(qs); qs=np.array(qs)[o]; gs=np.array(gs)[o]
sl=np.diff(gs)/np.maximum(np.diff(qs),1e-15); m=np.diff(qs)>1e-9
print("slope range of g: [%.4f, %.4f]"%(sl[m].min(), sl[m].max()))
# Lemma 54 with k = 2: identity spot check
for u in [0.34,0.4,4/9,0.49,0.5]:
    q,g=g_of_u(2,u); l=4/9-7/6*(q-1/3)
    print("u=%.4f q=%.4f g-l=%.6f (q-1/3)(1/2-u)=%.6f lower=%.6f"%(u,q,g-l,(q-1/3)*(0.5-u),0.5*(q-1/3)*(0.5-q)))
