"""Inverter: oscillation of the output error on the singular arc for the best controls, divided by the prediction (the wave with
the duty ratio u* and the local density of the switches).

python -m experiments.inverter_wave        -> results/inverter_wave.csv"""
from .common import *


def error(pb, ts, s0, t):
    """y - ref for an on-off control."""
    e = pb.e0(t) + s0*pb.G(t)
    for i, s in enumerate(ts):
        e = e + (1 if (s0 + i) % 2 == 0 else -1)*np.where(t > s, pb.G(np.maximum(t - s, 0)), 0)
    return e


def period(pb, N, t):
    """Predicted period 2/(N rho(t)) of the wave on the singular arc."""
    return 2*pb.density.Z/(N*(pb.kappa(t)*pb.beta(pb.ustar(t)))**.2)


def main():
    pb, rows = load("Inverter"), []
    t = np.linspace(0, pb.T, 40001)
    for N in (32, 128):
        ts, s0 = best_times("Inverter", N)
        e, arc, q = error(pb, ts, s0, t), ts[ts > pb.arc[0]], []
        for a, b in zip(arc[2:-4], arc[4:-2]):                               # one period, without the ends of the arc
            m, c = (t >= a) & (t <= b), (a + b)/2
            u = pb.ustar(c)
            q.append(np.ptp(e[m])/(2*u*(1 - u)*period(pb, len(ts), c)**2/8))         # sqrt(kappa) = 2, oscillation u(1-u)P^2/8
        rows.append([N, len(arc), np.median(q), np.mean(q)])
    write_csv("inverter_wave.csv", ["N", "switches on the arc", "observed/predicted, median", "mean"], rows)


if __name__ == "__main__":
    main()
