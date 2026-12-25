"""Cost of switching times for order-2 tracking problems  min 1/2 int_0^T e^2,  e(t) = e0(t) + (G * v')(t),
where G is the step response, g = G' (g(0) = 0), e0 the error for v = 0, and the relaxed solution is
bang-bang with switches tb, start value v0, up to its last switch tf and tracks exactly (e = 0) after it.

J(v) - V* = int psi (v - u*) + 1/2 int (e_v - e*)^2: both terms are nonnegative, nothing cancels."""
import numpy as np
from scipy.optimize import root

GX, GW = np.polynomial.legendre.leggauss(8)


def response(t, ts, s0, G):
    """Sum of step responses of the control (ts, s0) at the times t."""
    sg = (1 - 2*s0)*(-1.0)**np.arange(len(ts))
    d = t[:, None] - np.asarray(ts)[None, :]
    return s0*G(t) + np.where(d > 0, G(np.maximum(d, 0)), 0.0) @ sg


def value(t, ts, s0):
    return (s0 + np.searchsorted(ts, t, "right")) % 2


def gauss(k):
    """Gauss nodes and weights on the intervals between the knots k."""
    h = np.diff(k)
    return (k[:-1, None] + h[:, None]*(GX + 1)/2).ravel(), (h[:, None]*GW/2).ravel()


def switching_function(e0, G, g, tb, v0, deg=16):
    """psi(t) = int_t^tf g(s-t) e*(s) ds as Chebyshev interpolants between the switches of u*."""
    x = np.cos(np.pi*(np.arange(deg + 1) + .5)/(deg + 1))
    a, b = np.r_[0, tb[:-1]], tb
    k = np.unique(np.r_[np.linspace(0, tb[-1], 40), tb])
    val = np.empty((deg + 1, len(tb)))
    for i, y in enumerate(x):
        for j, t in enumerate(a + (b - a)*(y + 1)/2):
            s, w = gauss(np.r_[t, k[k > t]])
            val[i, j] = (w*g(s - t)) @ (e0(s) + response(s, tb[:-1], v0, G))
    cf = np.linalg.solve(np.polynomial.chebyshev.chebvander(x, deg), val)

    def psi(t):
        t = np.asarray(t, float)
        j = np.minimum(np.searchsorted(tb, t, "right"), len(tb) - 1)
        y = np.clip((2*t - a[j] - b[j])/(b[j] - a[j]), -1, 1)
        return np.where(t < tb[-1], np.polynomial.chebyshev.chebval(y, cf[:, j], tensor=False), 0.0)
    return psi


def make_cost(e0, G, g, dg, tb, v0, T, hmax=0.25):
    tf, psi = tb[-1], switching_function(e0, G, g, tb, v0)
    fixed = np.unique(np.r_[np.linspace(0, T, int(np.ceil(T/hmax)) + 1), tb])

    def cost(ts, s0):
        ts = np.asarray(ts, float)
        t, w = gauss(np.unique(np.r_[fixed, ts]))
        ev, early = e0(t) + response(t, ts, s0, G), t < tf
        ew = ev - np.where(early, e0(t) + response(t, tb[:-1], v0, G), 0.0)
        J = w @ (ew*ew/2 + np.where(early, psi(t)*(value(t, ts, s0) - value(t, tb, v0)), 0.0))
        sg = (1 - 2*s0)*(-1.0)**np.arange(len(ts))
        d = t[:, None] - ts[None, :]
        on, d = d > 0, np.maximum(d, 0)
        D = -sg*np.where(on, g(d), 0.0)       # d e_v / d t_i
        H = (D*w[:, None]).T @ D
        H[np.diag_indices(len(ts))] += sg*((w*ev) @ np.where(on, dg(d), 0.0))
        return J, D.T @ (w*ew) - sg*psi(ts), H
    cost.psi = psi
    return cost


def bang_part(e0, de0, G, g, guess, v0):
    """Switches t_1 < ... < t_K of the optimal bang-bang control that reaches e = e' = 0 at t_K, from
    guessed interval lengths.  A chattering arc is cut after K switches: the lost cost is of the order
    (t_K - t_{K-1})^5.  Solves psi(t_i) = 0 (i < K), e = e' = 0 at t_K, where
    psi(t) = int_t^{t_K} g(s-t) e ds + mu g(t_K-t); unknowns: logarithms of the lengths, and mu."""
    K = len(guess)

    def residual(y):
        d, r = np.exp(y[:K]), np.empty(K + 1)
        t = np.cumsum(d)
        S = np.r_[np.cumsum(d[::-1])[::-1], 0]            # time to go, natural scale of e is S^2
        err = lambda x: e0(x) + response(x, t[:-1], v0, G)
        for i in range(K - 1):
            s, w = gauss(np.unique(np.r_[np.linspace(t[i], t[-1], 12), t[i:]]))
            r[i] = ((w*g(s - t[i])) @ err(s) + y[K]*d[-1]**3*g(t[-1] - t[i]))/S[i + 1]**4
        x = t[-1:]
        r[K - 1] = err(x)[0]/S[K - 2]**2
        r[K] = (de0(x) + response(x, t[:-1], v0, g))[0]/S[K - 2]
        return r
    best = None
    for mu in (.1, -.1, 1, -1, 10, -10):
        s = root(residual, np.r_[np.log(guess), mu], tol=1e-13)
        if best is None or np.abs(s.fun).max() < np.abs(best.fun).max():
            best = s
    return np.cumsum(np.exp(best.x[:K])), np.abs(best.fun).max()
