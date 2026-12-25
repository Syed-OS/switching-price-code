"""Second program for the placement rule before a chattering junction (Section S3 of the supplement): the row "Fuller" of the table,
computed from the text only.  u* has the bang arcs 0, 1, 0, ... with the ratio r up to tc and is 1/2 on (tc, tc + 2)."""
import numpy as np
import pytest

c = np.sqrt((-1/12 + np.sqrt(1/144 + 4/18))/2)                    # switching curve x1 = -c x2|x2|,  c^4 + c^2/12 = 1/18
r = np.sqrt((.5 - c)/(.5 + c))
t1 = 1/np.sqrt(.5 + c)
tc, K = 2*t1/(1 - r), 40
T = tc + 2
sw = np.r_[t1, t1 + np.cumsum(t1*(1 + r)*r**np.arange(K - 1))]
G, W = np.polynomial.legendre.leggauss(6)
e, val = np.r_[0, sw, tc, T], np.r_[np.arange(K) % 2, .5, .5]
I0, I1 = np.r_[0, np.cumsum(val*np.diff(e))], np.r_[0, np.cumsum(val*np.diff(e**2)/2)]


def cost(s, relaxed=False):
    """1/2 int x1^2 for x1'' = 2 v - 1, x(0) = (1, 0), v = 0 at first; relaxed: v = 1/2 after tc."""
    b = np.unique(np.r_[0, s, tc, T])
    h = np.diff(b)/2
    t = (b[:-1] + h)[:, None] + h[:, None]*G
    x = 1 - t**2/2
    for i, q in enumerate(s):
        x = x + (-1.)**i*np.maximum(t - q, 0)**2
    if relaxed:
        x = x + np.maximum(t - tc, 0)**2/2
    return .5*np.sum(h[:, None]*W*x*x)


V = cost(sw, True)


def moments(x):
    j = np.clip(np.searchsorted(e, x, 'right') - 1, 0, len(val) - 1)
    return I0[j] + val[j]*(x - e[j]), I1[j] + val[j]*(x*x - e[j]**2)/2


def rule(N, k, gaps):
    """Cost of the control with k bang arcs and one pulse (gap) in each of the following cells."""
    kept = k if (k % 2 == 0) != gaps else k - 1                       # is there a switch at t_k?
    n = (N - kept)//2
    if n < 1:
        return np.inf
    x = np.linspace(sw[k - 1], T, n + 1)                              # u* = 1/2, so the continued density is constant
    if x[1] < tc:
        return np.inf
    m0, m1 = (np.diff(m) for m in moments(x))
    if gaps:
        m0, m1 = np.diff(x) - m0, np.diff(x**2)/2 - m1
    f = np.zeros(n + 1)
    f[1:-1] = (x[1] - x[0])**2/64                                     # theta (1 - theta^2) P^2/24, theta = 1/2
    z = (m1 - np.diff(f))/m0
    a, b = z - m0/2, z + m0/2
    if np.any(a < x[:-1]) or np.any(b > x[1:]):
        return np.inf
    return cost(np.r_[sw[:kept], np.stack([a, b], 1).ravel()])


def test_relaxed_problem():
    assert abs(tc - 2.715195) < 1e-6 and abs(V - .382008773863) < 1e-11


@pytest.mark.parametrize("N, ratio, printed", [(8, 2.712, 2.489), (16, 1.869, 1.503), (32, 1.452, 1.170), (64, 1.241, 1.114), (128, 1.131, 1.054)])
def test_row(N, ratio, printed):
    J = {(k, g): rule(N, k, g) for k in range(1, min(N, 16)) for g in (False, True)}
    best = min(J, key=J.get)
    assert not best[1]
    assert abs((J[best] - V)*N**4*15/2/ratio - printed) < 1.1e-3


@pytest.mark.parametrize("n, worst", [(100, 9.4), (400, 3.5), (800, 2.9)])
def test_rounding_ties(n, worst):
    """Rounding with at most 8 switches: exact ties must not be lost when the primitive of u* has errors of 1e-10
    (then the loss would be 18.2 and 9.2 times the best one for 400 and 800 cells)."""
    from switchlaw.rounding import bounded_rounding
    noise = 3e-10*np.random.default_rng(0).standard_normal(n + 1)
    ts, s0, eta = bounded_rounding(lambda t: moments(np.minimum(t, T*(1 - 1e-15)))[0] + noise, T, n, 8)
    assert s0 == 0 and len(ts) <= 8
    assert (cost(ts) - V)*8**4*15/2/2.712 < worst
