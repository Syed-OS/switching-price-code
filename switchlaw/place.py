"""The placement rule: switching times from the relaxed solution alone, without optimization (orders a <= 2)."""
import numpy as np


def switches(on, T, eps=1e-12):
    """Switching times and start value of the indicator function of a union of intervals."""
    out = []
    for a, b in sorted((max(a, 0.0), min(b, T)) for a, b in on if b - a > 1e-12):
        if out and a <= out[-1][1] + eps*T:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    s0 = int(bool(out) and out[0][0] <= eps*T)
    return np.array([t for ab in out for t in ab if eps*T < t < T*(1 - eps)]), s0


def pulses(pb, c, gaps=False, shift=None):
    """Steps 2 and 3 of the rule: one pulse in every cell [c_i, c_{i+1}], as rows (start, end).

    The length of the pulse is the integral of u* over the cell and its centre is the centroid of u*.
    For order two the centre is moved to the left by (f_{i+1} - f_i)/length, f = theta (1-theta^2) P^2/24
    inside and f = 0 at the ends (shift=False switches this off).  gaps: the same for 1 - u*."""
    c = np.asarray(c, float)
    mass, first = pb.moments(c)
    theta = pb.ustar(c)
    if gaps:
        mass, first, theta = np.diff(c) - mass, np.diff(c**2)/2 - first, 1 - theta
    f = np.zeros(len(c))
    if pb.order == 2 if shift is None else shift:
        f[1:-1] = theta[1:-1]*(1 - theta[1:-1]**2)/24*((c[2:] - c[:-2])/2)**2
    centre = (first - np.diff(f))/mass
    return np.stack([centre - mass/2, centre + mass/2], 1)


def _continued(pb, a):
    """Fraction s in [0,1] -> time in [a, end of the singular arc].  If a lies before the arc, in the
    chattering part, the density is continued as a constant."""
    a0, d = pb.arc[0], pb.density
    if a == a0:
        return d.quantile
    rate = float((pb.kappa(a0)*pb.beta(pb.ustar(a0)))**(1/(2*pb.order + 1)))
    ext = (a0 - a)*rate

    def time(s):
        m = np.asarray(s, float)*(d.Z + ext) - ext
        return np.where(m < 0, a0 + m/rate, d.quantile(np.maximum(m, 0)/d.Z))
    return time


def placement_rule(pb, N):
    """A control with at most N switches.  -> ts, s0

    Without chattering: u* is unchanged on the bang arcs, and the singular arc is divided into cells of
    equal mass with one pulse per cell.  If u* chatters before the singular arc, its first k bang arcs
    are kept and the cells start right after them; all k are tried, with one pulse per cell and with one
    gap per cell, and the cheapest of these few controls is returned."""
    if not pb.chatters:
        bang = [(a, b) for a, b, v in pb.bang if v == 1]
        for n in range(N//2 + 1, 0, -1):
            ts, s0 = switches(bang + [tuple(x) for x in pulses(pb, pb.density.quantile(np.linspace(0, 1, n + 1)))], pb.T)
            if len(ts) <= N:
                return ts, s0
    best = None
    for a in [p[0] for p in pb.bang]:
        kept = [(x, min(y, a)) for x, y, v in pb.bang if v == 1 and x < a]
        for gaps in (False, True):
            for n in range(N//2 + 1, 0, -1):
                c = _continued(pb, a)(np.linspace(0, 1, n + 1))
                if c[1] < pb.arc[0]:
                    continue                  # the first cell has to contain the rest of the chattering
                x = np.r_[c[0], pulses(pb, c, gaps).ravel(), c[-1]]
                if np.any(np.diff(x) < 0):
                    continue                  # a pulse does not fit into its cell
                ts, s0 = switches(kept + [tuple(y) for y in (x if gaps else x[1:-1]).reshape(-1, 2)], pb.T)
                if len(ts) <= N:
                    f = pb.cost(ts, s0)[0]
                    best = (f, ts, s0) if best is None or f < best[0] else best
                    break
    return best[1:]


def equal_mass_start(pb, N, phase, bang):
    """Starting point with N switches: the given bang arcs of u*, and pulses with equal distances in mass.

    phase = 1: the pulses start in the middle of an off phase; phase = 0: in the middle of an on phase.
    If u* chatters, the pulses begin after the last one of the given bang arcs."""
    a, b = pb.arc
    time = _continued(pb, (bang[-1][1] if bang else 0.0) if pb.chatters else a)
    for M in range(N + 2, 0, -1):
        s = (2*np.arange(-1, M//2 + 2) + phase)/M
        s = s[(s >= -1e-12) & (s <= 1 + 1e-12)]
        w = pb.ustar(np.clip(time(np.clip(s, 0, 1)), a + 1e-9, b - 1e-9))/M
        on = list(zip(time(np.clip(s - w, 0, 1)), time(np.clip(s + w, 0, 1))))
        ts, s0 = switches([(p, r) for p, r, v in bang if v == 1] + on, pb.T)
        if len(ts) == N:
            return ts, s0
    return None
