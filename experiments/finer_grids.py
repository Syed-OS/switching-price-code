"""Rounding with a bound on the number of switches on grids that are finer than those in rules.py: with a chattering junction the loss
depends strongly on the grid.

python -m experiments.finer_grids        -> results/finer_grids.csv"""
from .common import *
from switchlaw.rounding import bounded_rounding


def solve(name, N, n):
    pb = load(name)
    ts, s0, _ = bounded_rounding(pb.primitive, pb.T, n, N)
    return len(ts), pb.cost(ts, s0)[0]


def main():
    best = best_losses()
    tasks = [(p, N, n) for p in ("Fuller", "Inverter") for N in (64, 128) for n in (6400, 12800, 15000, 20000, 25600)]
    write_csv("finer_grids.csv", ["problem", "N", "cells of the grid", "switches used", "loss/best"],
              [[*t, used, f/best[t[0], t[1]]] for t, (used, f) in zip(tasks, parallel(solve, tasks))])


if __name__ == "__main__":
    main()
