"""Controls that are computed without optimizing the switching times: the placement rule, sum-up rounding and rounding with a
bound on the number of switches; the losses are divided by the best loss that was found (results/best.csv).

python -m experiments.rules        -> results/rules.csv"""
from .common import *
from switchlaw import placement_rule
from switchlaw.rounding import bounded_rounding, sum_up_rounding

GRIDS = (*range(3, 1501), 1600, 3200, 6400, 12800)                       # numbers of cells


def rule(name):
    pb = load(name)
    out = []
    for N in NS:
        ts, s0 = placement_rule(pb, N)
        out.append((N, len(ts), "", pb.cost(ts, s0)[0]))
    return out


def sum_up(name, halved=False):
    """Best of all grids that lead to at most N switches."""
    pb, res = load(name), []
    for n in GRIDS:
        ts, s0 = sum_up_rounding(pb.primitive, pb.T, n, halved)
        if 0 < len(ts) <= max(NS):
            res.append((pb.cost(ts, s0)[0], len(ts), n))
    out = []
    for N in NS:
        f, used, n = min(r for r in res if r[1] <= N)
        out.append((N, used, n, f))
    return out


def sum_up_halved(name):
    return sum_up(name, True)


def bounded(name):
    """Best of all grids, and the median over the grids with 4N to 1500 cells."""
    pb, out = load(name), []
    for N in NS:
        res = []
        for n in GRIDS:
            ts, s0, _ = bounded_rounding(pb.primitive, pb.T, n, N)
            if len(ts):
                res.append((pb.cost(ts, s0)[0], len(ts), n))
        f, used, n = min(res)
        out.append((N, used, n, f, float(np.median([f for f, _, n in res if 4*N <= n <= 1500]))))
    return out


METHODS = {"placement rule": rule, "sum-up rounding": sum_up, "sum-up rounding, halved ends": sum_up_halved,
           "rounding with a bound": bounded}


def solve(method, name):
    res = METHODS[method](name)
    print(method, name, "done", flush=True)
    return res


def main():
    best = best_losses()
    tasks = [(m, p) for m in reversed(METHODS) for p in PROBLEMS]
    out = dict(zip(tasks, parallel(solve, tasks)))
    write_csv("rules.csv", ["method", "problem", "N", "switches used", "cells of the grid", "loss", "loss/law", "loss/best", "median/best"],
              [[m, p, N, used, n, f, f/load(p).law(N), f/best[p, N], *(x/best[p, N] for x in median)]
               for m in METHODS for p in PROBLEMS for N, used, n, f, *median in out[m, p]])


if __name__ == "__main__":
    main()
