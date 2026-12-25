"""Behaviour of u* at the ends of the singular arc of the problems Flux and Temperature.

The relaxed problem is solved again on meshes that are refined geometrically at both ends e of the arc.  The exponent p in
min(u*, 1-u*) ~ |t-e|^p is the slope of a straight line through the logarithms of the cell values with near < |t-e| < far.

python -m experiments.end_exponent        -> results/end_exponent.csv"""
from .common import *
from switchlaw.rod import junctions

SMALLEST = {"Flux": 1e-5, "Temperature": 2e-7}                        # cells next to the junctions; rounding errors forbid smaller ones
RANGES = {"Flux": (1e-4, 1e-3), "Temperature": (2e-6, 2e-5)}          # near, far


def mesh(ends, smallest, ratio=1.1):
    """Cells whose sizes grow by the factor ratio with the distance from the ends, up to 1/300."""
    def steps(length):
        d, h = [0.], smallest
        while d[-1] + h < length:
            d.append(d[-1] + h)
            h = min(h*ratio, 1/300)
        return np.array(d[:-1] if len(d) > 2 else d)
    a, b = ends
    half = steps((b - a)/2)
    return np.unique(np.r_[0, a - steps(a), a + half, b - half, b + steps(1 - b), 1])


def refined(pb):
    """Relaxed control on the refined mesh; the mesh follows the junctions until they no longer move."""
    tau, u, ends = pb.tau, pb.u, pb.arc
    for _ in range(30):
        new = mesh(ends, SMALLEST[pb.name])
        u = np.interp((new[1:] + new[:-1])/2, (tau[1:] + tau[:-1])/2, u)
        tau = new
        u, _ = pb._solve(tau, u)
        j = junctions(tau, u)
        if (j[0], j[-1]) == tuple(ends):
            break
        ends = j[0], j[-1]
    return tau, u, ends


def main():
    rows = []
    for name in ("Flux", "Temperature"):
        pb = load(name)
        tau, u, ends = refined(pb)
        t, mu = (tau[1:] + tau[:-1])/2, np.minimum(u, 1 - u)
        near, far = RANGES[name]
        for side, d in (("left", t - ends[0]), ("right", ends[1] - t)):
            on = (d > near) & (d < far) & (mu > 0)
            rows.append([name, side, near, far, int(on.sum()), np.polyfit(np.log(d[on]), np.log(mu[on]), 1)[0], 1 - pb.order])
    write_csv("end_exponent.csv", ["problem", "end of the arc", "near", "far", "cells", "p", "1 - a"], rows)


if __name__ == "__main__":
    main()
