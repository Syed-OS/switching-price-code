"""Methods for comparison: controls on a uniform grid that approximate the integral of u*.

U: function t -> int_0^t u*."""
import numba as nb
import numpy as np


def to_switches(v, t):
    """Switching times and first value of the control with the values v on the cells between the points t."""
    j = np.flatnonzero(np.diff(v)) + 1
    return t[j], int(v[0])


def sum_up_rounding(U, T, n, halved=False):
    """Sum-up rounding on n uniform cells; halved: the first and the last cell have half the length of the others."""
    t = np.r_[0, np.arange(n - 1) + .5, n - 1]*T/(n - 1) if halved else np.arange(n + 1)*T/n
    target, h = U(t[1:]), np.diff(t)
    v, done = np.zeros(n, int), 0.0
    for i in range(n):
        if target[i] - done >= h[i]/2 - 1e-9*T/n:             # a tie counts, also after rounding errors
            v[i] = 1
            done += h[i]
    return to_switches(v, t)


@nb.njit
def _sweep(U, K, W, eta, weight, prev):
    """U_i = int_0^{t_i} u*/h.  State after i cells: (switches k, last value v, ones j = floor(U_i)-W+jj).
    eta < 0: value = max error; eta >= 0: value = weighted sum of squared errors, subject to max error <= eta."""
    n, S = len(U) - 1, 2*W + 2
    F = np.full((K + 1, 2, S), np.inf)
    for i in range(n):
        base, new = int(np.floor(U[i + 1])) - W, np.full((K + 1, 2, S), np.inf)
        old = int(np.floor(U[i])) - W
        for v in range(2):
            for jj in range(S):
                j = base + jj                         # ones after cell i+1
                err, jo = abs(j - U[i + 1]), j - v - old
                if j < 0 or (eta >= 0 and err > eta) or (i > 0 and not 0 <= jo < S) or (i == 0 and j != v):
                    continue
                for k in range(K + 1):
                    if i == 0:
                        f, p = (0.0 if k == 0 else np.inf), v
                    else:
                        f, p = F[k, v, jo], v
                        if k > 0 and F[k - 1, 1 - v, jo] < f:
                            f, p = F[k - 1, 1 - v, jo], 1 - v
                    if f < np.inf:
                        new[k, v, jj] = max(f, err) if eta < 0 else f + weight[i]*err*err
                        prev[i, k, v, jj] = p
        F = new
    return F


def bounded_rounding(U, T, n, N, weight=None, W=20):
    """Exact minimizer of max_t |int_0^t (v - u*)| over the controls on n uniform cells with at most N switches (the
    combinatorial integral approximation with a bound on the number of switches), by dynamic programming.

    Among all minimizers the one with the smallest (weighted) sum of squared errors is returned.  -> ts, s0, max error"""
    u = U(np.arange(n + 1)*T/n)*n/T
    weight = np.ones(n) if weight is None else weight
    while True:                               # the window |j - u_i| <= W has to contain the optimal path
        prev = np.zeros((n, N + 1, 2, 2*W + 2), np.int8)
        eta = _sweep(u, N, W, -1.0, weight, prev).min()
        if eta <= W - 1:
            break
        W *= 2
    F = _sweep(u, N, W, eta + 1e-5, weight, prev)     # in units of the cell; well above the rounding errors of U, so that no tie is lost
    k, v, jj = np.unravel_index(np.argmin(F), F.shape)
    j, out = int(np.floor(u[n])) - W + jj, np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        out[i] = v
        p = prev[i, k, v, j - (int(np.floor(u[i + 1])) - W)]
        j, k, v = j - v, k - (p != v), p
    return (*to_switches(out, np.arange(n + 1)*T/n), eta*T/n)
