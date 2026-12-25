"""Exhaustive search for N = 3, ..., 6: all choices of N switching times on a uniform grid with both start values, then
Newton's method from the 100 best grid points for each start value; comparison with the multistart of best.py.

This is not a proof of global optimality, but the search covers the whole set of controls up to the size of the grid.
python -m experiments.exhaustive        -> results/exhaustive.csv"""
from itertools import combinations

from .common import *
from .best import best_known
from switchlaw import descend


def solve(name, N):
    pb = load(name)
    t = pb.grid_times(N)
    c, L, Q = pb.quadratic_form(np.r_[0, t])
    C = np.array(list(combinations(range(1, len(t) + 1), N)))
    starts, error = [], 0.
    for s0 in (0, 1):
        s = np.r_[s0, (1 - 2*s0)*(-1.0)**np.arange(N)]                       # jumps at 0, t_1, ..., t_N
        J = np.full(len(C), c + s0*(L[0] + s0*Q[0, 0]/2))
        for i in range(N):
            a = C[:, i]
            J += s[i + 1]*(L[a] + s0*Q[0, a]) + Q[a, a]/2
            for j in range(i):
                J += s[i + 1]*s[j + 1]*Q[C[:, j], a]
        top = np.argsort(J)[:100]
        starts += [(J[i], t[C[i] - 1], s0) for i in top]
        error = max(error, abs(pb.cost(starts[-100][1], s0)[0] - J[top[0]]))
    runs = [descend(pb.cost, ts, s0, pb.T) for _, ts, s0 in starts]
    best = min(runs, key=lambda r: r[2])
    other = best_known(pb, N, 50, SEED + 1)[0]
    print(f"{name} N={N}: {best[2]:.10g} {other[0]:.10g}", flush=True)
    return [name, N, len(t), 2*len(C), min(s[0] for s in starts), best[2], len(best[0]), other[0], len(other[1]),
            abs(other[0]/best[2] - 1) < 1e-6, error]


def main():
    write_csv("exhaustive.csv", ["problem", "N", "grid times", "controls", "best loss on the grid", "after Newton's method", "switches used",
                                 "loss of the multistart", "its switches", "agrees", "error of the grid formula"],
              parallel(solve, [(p, N) for p in PROBLEMS for N in (3, 4, 5, 6)]))


if __name__ == "__main__":
    main()
