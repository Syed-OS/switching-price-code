"""Second program for the global minima of order two (Section S3 of the supplement), written from the text of the supplement only.
x'' = u, cost 1/2 int (1+t)(x-x*)^2 dt + alpha (number of switches), u* = .3 + .4 t, all switching times on a grid."""
import numpy as np
import pytest


def lattice_minimum(N, m):
    g, w = np.polynomial.legendre.leggauss(5); g = (g+1)/2; w = w/2
    tt = (np.arange(200000)+.5)/200000; u = .3+.4*tt
    beta = u**2*(1-u)**2*(1+2*u-2*u*u)/45
    Z = np.mean(((1+tt)*beta)**.2); alpha = 2*Z**5/N**5
    n = N//2*m; h = 1/n                                    # m grid points per predicted period 2/N
    U1 = lambda t: .3*t+.2*t*t; U2 = lambda t: .15*t*t+.2*t**3/3
    A = int(.6*m)+2; B = int(.16*m*m)+4             # bands of k1 and k2 around the relaxed values
    c1 = lambda i: int(round(U1(i*h)/h)); c2 = lambda i: int(round(2*U2(i*h)/h**2))
    K1, K2 = np.arange(-A, A+1), np.arange(-B, B+1); inf = 1e9
    V = np.full((2, 2*A+1, 2*B+1), inf); C = np.zeros(V.shape, int)
    V[:, A, B] = 0
    for i in range(n):
        if i:
            a, b = V[0].copy(), V[1].copy(); ca, cb = C[0].copy(), C[1].copy()
            s = b+alpha < a; V[0][s] = b[s]+alpha; C[0][s] = cb[s]+1
            s = a+alpha < b; V[1][s] = a[s]+alpha; C[1][s] = ca[s]+1
        t = i*h; W = np.full_like(V, inf); D = np.zeros_like(C); d1, d2 = c1(i)-c1(i+1), c2(i)-c2(i+1)
        k2 = c2(i)+K2
        for v in (0, 1):
            for j, k in enumerate(c1(i)+K1):
                jn = j+v+d1
                if not 0 <= jn <= 2*A: continue
                row = V[v, j]
                if row.min() >= inf/2: continue
                q = k*h*g*h+v*(g*h)**2/2-U2(t+g*h)          # x2 at Gauss nodes minus h^2 k2/2
                cost = h/2*(((h*h/2*k2)[:, None]+q)**2@(w*(1+t+g*h)))
                s = 2*k+v+d2; lo, hi = max(0, s), min(2*B+1, 2*B+1+s)
                if lo >= hi: continue
                W[v, jn, lo:hi] = (row+cost)[lo-s:hi-s]; D[v, jn, lo:hi] = C[v, j, lo-s:hi-s]
        V, C = W, D
    i = np.unravel_index(V.argmin(), V.shape); k = C[i]; loss = V[i]-alpha*k
    return k, loss/(Z**5/2/k**4)


@pytest.mark.parametrize("N, m, n, ratio", [(16, 24, 15, .9091), (16, 48, 15, .8499), (32, 24, 31, .9840)])
def test_table(N, m, n, ratio):
    k, r = lattice_minimum(N, m)
    assert k == n
    assert abs(r - ratio) < 6e-5
