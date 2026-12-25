"""Optimization of the switching times: safeguarded Newton method with exact derivatives, and multistart.

A control is a list ts of switching times and the value s0 (0 or 1) before the first of them;
cost(ts, s0) returns the loss, its gradient and its Hessian with respect to ts."""
import numpy as np


def newton(cost, ts, s0, T, maxit=200, tol=1e-9, gap=1e-5):
    """Minimize cost(ts, s0) over 0 < t_1 < ... < t_N < T.

    Negative curvature is reflected; the damping mu grows until the step keeps the order of the
    switches (no interval shrinks by more than one half) and decreases the cost.
    Returns (ts, value, info).  info["ok"] = strict local minimum: positive Hessian, the decrease
    still predicted by the quadratic model is below tol*value, and no interval collapsed (< gap*T/(N+1))."""
    ts = np.array(ts, float)
    f, g, H = cost(ts, s0)
    ok, mu = False, 0.0
    for _ in range(maxit):
        gaps = np.diff(np.r_[0, ts, T])
        if gaps.min() < gap*T/len(gaps):
            break
        d = 1/np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-12*np.abs(H).max() + 1e-300))
        w, V = np.linalg.eigh(H*d[:, None]*d)
        c, lam = V.T @ (d*g), np.maximum(np.abs(w), 1e-15*np.abs(w).max() + 1e-100)
        shrink = np.max(-np.diff(np.r_[0, -d*(V @ (c/lam)), 0])/gaps)
        if w[0] > 0 and np.sum(c*c/lam)/2 < tol*abs(f) and shrink < .01:
            ok = True
            break
        moved = False
        for _ in range(60):
            step = -d*(V @ (c/(lam + mu)))
            if np.max(-np.diff(np.r_[0, step, 0])/gaps) <= .5:
                new = cost(ts + step, s0)
                if new[0] < f:
                    moved = True
                    break
            mu = max(4*mu, 1e-8)
        if not moved:
            break
        ts, (f, g, H), mu = ts + step, new, (mu/16 if mu > 1e-8 else 0.0)
    small = np.diff(np.r_[0, ts, T]).min() < gap*T/(len(ts) + 1)
    return ts, f, dict(ok=ok, collapsed=bool(small))


def _repair(cost, ts, s0, T, per=8):
    """An interval has collapsed: remove it and put a short pulse where it helps most, if it helps.

    Pulses of length zero do not change the control, and the gradient of the cost with respect to
    their ends is the switching function; it is sampled at `per` points of every interval."""
    N, k = len(ts), int(np.argmin(np.diff(np.r_[0, ts, T])))
    if k == 0:
        ts, s0 = ts[1:], 1 - s0
    else:
        ts = np.delete(ts, [k - 1, k] if k < N else [k - 1])
    ends = np.r_[0, ts, T]
    room = np.repeat(np.diff(ends), per)
    grid = np.repeat(ends[:-1], per) + room*np.tile((np.arange(per) + .5)/per, len(ends) - 1)
    both = np.sort(np.r_[ts, grid, grid])
    phi = cost(both, s0)[1][np.searchsorted(both, grid) + 1]     # d cost / d length of a pulse at grid
    if len(ts) == N - 2:
        j = np.argmin(phi*room)
        if phi[j] >= 0:                                   # no pulse decreases the cost
            return ts, s0
        return np.sort(np.r_[ts, grid[j] - .03*room[j], grid[j] + .03*room[j]]), s0
    if min(phi[0], phi[-1]) >= 0:                         # one switch was lost at 0 or T: try both ends
        return ts, s0
    return (np.r_[ts, T - .1*room[-1]], s0) if phi[-1] < phi[0] else (np.r_[.1*room[0], ts], 1 - s0)


def descend(cost, ts, s0, T, repairs=10):
    """newton, and after every collapse of an interval _repair and newton again.  The result has at
    most as many switches as the start.  -> ts, s0, value, info."""
    for r in range(repairs + 1):
        ts, f, info = newton(cost, ts, s0, T)
        if info["ok"] or len(ts) < 2 or not info["collapsed"] or r == repairs:
            return ts, s0, f, info
        ts, s0 = _repair(cost, ts, s0, T)


def multistart(cost, starts, T, repairs=10):
    """Run descend from many (ts, s0, label).  -> best (loss, ts, s0, label), list of (loss, ok, label).

    A run that has not converged still ends with an admissible control, so its loss is an upper bound."""
    best, runs = (np.inf, None, None, None), []
    for ts, s0, label in starts:
        x, s, f, info = descend(cost, ts, s0, T, repairs)
        runs.append((f, info["ok"], label))
        if f < best[0]:
            best = (f, x, s, label)
    return best, runs
