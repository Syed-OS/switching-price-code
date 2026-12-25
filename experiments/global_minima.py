"""Global minima for a problem of order two:  x'' = v, x(0) = x'(0) = 0, minimize 1/2 int_0^1 (1+t) (x - x*)^2 dt + alpha (number of
switches) over all on-off controls whose switching times are multiples of h.  Here x* is the state that belongs to u* = .3 + .4 t.

In the unit h the numbers X = int v and Y = 2 int int v are integers at the grid points: X -> X + v, Y -> Y + 2 X + v.  So dynamic
programming on this lattice is exact; only states with |X - int u*| <= A and |Y - 2 int int u*| <= B are kept (larger windows do not
change the result).  A minimizer with n switches is also a global minimizer on the grid under the bound "at most n switches".
The price alpha is chosen such that the law predicts N switches.  The values for the steps h and h/2 are extrapolated to h = 0 (error
of order h^2) and compared with a local optimization of n switching times without a grid, which starts from the placement rule.

python -m experiments.global_minima        -> results/global_minima.csv"""
from numba import njit

from .common import *
from switchlaw import newton, placement_rule
from switchlaw.problems import DoubleIntegrator

PERIOD = (24, 48, 96)                         # grid points per period of the predicted wave
X, W = np.polynomial.legendre.leggauss(5)
X, W = (X + 1)/2, W/2


@njit
def sweep(V, count, cx, cy, A, B, K, alpha, target, weight, s):
    """V[v, i, j]: least cost of reaching X = cx + i - A, Y = cy + j - B with the last value v; count: number of its switches."""
    nx, ny = 2*A + 1, 2*B + 1
    V1, count1 = np.empty_like(V), np.empty_like(count)
    for k in range(K):
        dx, dy = cx[k + 1] - cx[k], cy[k + 1] - cy[k]
        V1[:] = np.inf
        count1[:] = 0
        for i in range(nx):
            x = cx[k] + i - A
            for v in range(2):
                i1, shift = i + v - dx, 2*x + v - dy
                if i1 < 0 or i1 >= nx:
                    continue
                for j in range(max(0, -shift), min(ny, ny - shift)):
                    a, b, n = V[v, i, j], V[1 - v, i, j] + alpha, count[v, i, j]
                    if b < a:
                        a, n = b, count[1 - v, i, j] + 1
                    if a == np.inf:
                        continue
                    y, e = .5*(cy[k] + j - B), 0.
                    for g in range(len(s)):
                        d = y + x*s[g] + v*s[g]*s[g]/2 - target[k, g]
                        e += weight[k, g]*d*d
                    V1[v, i1, j + shift] = a + e
                    count1[v, i1, j + shift] = n
        V, V1, count, count1 = V1, V, count1, count
    return V, count


def grid_minimum(N, per):
    """-> number of switches of the best control, its loss divided by Z^5/(2 n^4)"""
    pb = DoubleIntegrator()
    alpha = 2*pb.density.Z**5/N**5
    K, A, B = per*N//2, per//2, int(.55*per*per)
    h = 1/K
    t = np.arange(K + 1)*h
    cx, cy = np.rint((.3*t + .2*t*t)/h).astype(np.int64), np.rint(2*pb.xstar(t)/h**2).astype(np.int64)
    s = t[:-1, None] + X*h
    V = np.full((2, 2*A + 1, 2*B + 1), np.inf)
    V[:, A, B] = 0
    V, count = sweep(V, np.zeros(V.shape, np.int32), cx, cy, A, B, K, alpha, pb.xstar(s)/h**2, (1 + s)*W*h**5/2, X)
    m = np.unravel_index(np.argmin(V), V.shape)
    n = int(count[m])
    print(f"N={N}, {per} grid points per period: {n} switches", flush=True)
    return n, (V[m] - alpha*n)/pb.law(n)


def local_minimum(n):
    """Loss of the locally optimal control with n switches, divided by Z^5/(2 n^4)."""
    pb = DoubleIntegrator()
    ts, s0 = placement_rule(pb, n + n % 2)
    starts = [(ts, s0)] if n % 2 == 0 else [(ts[1:], 1 - s0), (ts[:-1], s0)]
    return min(newton(pb.cost, x, s, 1.)[1] for x, s in starts)/pb.law(n)


def main():
    Ns = (16, 32, 64, 128)
    tasks = [(N, p) for N in reversed(Ns) for p in reversed(PERIOD)]
    out = dict(zip(tasks, parallel(grid_minimum, tasks)))
    rows = []
    for N in Ns:
        n, r1 = out[N, PERIOD[1]]
        m, r2 = out[N, PERIOD[2]]
        assert n == m
        rows.append([N, n, *(out[N, p][0] for p in PERIOD), *(out[N, p][1] for p in PERIOD), (4*r2 - r1)/3, local_minimum(n)])
    write_csv("global_minima.csv", ["N", "n", *(f"switches, {p} points" for p in PERIOD), *(f"ratio, {p} points" for p in PERIOD),
                                    "extrapolated", "local optimization"], rows)


if __name__ == "__main__":
    main()
