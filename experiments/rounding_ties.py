"""Rounding with a bound on the number of switches for Fuller's problem: u* is constant on the singular arc, so the minimizer of the
largest deviation is not unique, also if the sum of the squared deviations is minimized among them.  Here the squares get
weights 1 + 1e-7*(random number), which is a random choice among the ties.  Smallest and largest value of the table entry.

python -m experiments.rounding_ties        -> results/rounding_ties.csv"""
from .common import *
from .rules import GRIDS
from switchlaw.rounding import bounded_rounding


def solve(N, j):
    pb, rng = load("Fuller"), np.random.default_rng([SEED, N, j])
    losses = []
    for n in GRIDS:
        ts, s0, _ = bounded_rounding(pb.primitive, pb.T, n, N, 1 + 1e-7*rng.random(n))
        losses.append(pb.cost(ts, s0)[0])
    return min(losses)


def main():
    draws, best = {8: 200, 16: 200, 32: 200, 64: 100, 128: 60}, best_losses()
    tasks = [(N, j) for N in reversed(draws) for j in range(draws[N])]
    out = dict(zip(tasks, parallel(solve, tasks)))
    rows = []
    for N, k in draws.items():
        r = [out[N, j]/best["Fuller", N] for j in range(k)]
        rows.append([N, k, min(r), max(r)])
    write_csv("rounding_ties.csv", ["N", "random choices", "smallest", "largest"], rows)


if __name__ == "__main__":
    main()
