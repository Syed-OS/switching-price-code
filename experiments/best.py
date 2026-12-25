"""Best on-off controls with at most N switches: Newton's method for the switching times from many starting points.

python -m experiments.best        -> results/best.csv, results/best_times.json"""
from .common import *
from switchlaw import equal_mass_start, multistart, placement_rule


def systematic_starts(pb, N):
    """The placement rule, and pulses with equal distances in mass in two phases, with and without the first bang arc of
    u*.  If u* chatters, the pulses follow after k bang arcs of u*, for all k such that the rest of the chattering lasts
    between .02 and 10 periods."""
    out = []
    ts, s0 = placement_rule(pb, N)
    if len(ts) == N:
        out.append((ts, s0, "rule"))
    bangs = [pb.bang, pb.bang[1:]]
    if pb.chatters:
        a = pb.arc[0]
        rho = (float(pb.kappa(a))*pb.beta(pb.ustar(a)))**(1/(2*pb.order + 1))/pb.density.Z
        rest = (a - np.array([p[1] for p in pb.bang]))*N*rho/2
        bangs = [pb.bang[:k + 1] for k in range(min(N - 1, len(rest))) if .02 < rest[k] < 10] or [pb.bang[:1]]
    for phase in (0, 1):
        for bang in bangs:
            start = equal_mass_start(pb, N, phase, bang)
            if start is not None:
                out.append((*start, f"equal mass, phase {phase}, {len(bang)} bang arcs"))
    return out


def random_starts(pb, N, n, rng):
    """Half uniform in time, half distributed like the predicted density (and uniform before the singular arc)."""
    out, a = [], pb.arc[0]
    for i in range(n):
        t = rng.random(N)*pb.T
        if i % 2 == 0:
            t = np.where(t < a, t, pb.density.quantile(rng.random(N)))
        out.append((np.sort(t), int(rng.integers(2)), "random"))
    return out


def best_known(pb, N, nrandom, seed=SEED):
    rng = np.random.default_rng([seed, N])
    return multistart(pb.cost, systematic_starts(pb, N) + random_starts(pb, N, nrandom, rng), pb.T, repairs=10 if N <= 16 else 3 if N <= 64 else 0)


def solve(name, N):
    pb = load(name)
    # "at most N switches": N-1 switches are tried too, because the parity matters if u* starts or ends with a bang arc
    res = [best_known(pb, n, {8: 40, 16: 30}.get(N, 0)) for n in (N, N - 1)]
    (f, ts, s0, label), _ = min(res, key=lambda r: r[0][0])
    runs = res[0][1] + res[1][1]
    print(f"{name} N={N}: ratio {f/pb.law(N):.5f}, {len(ts)} switches", flush=True)
    return ([name, pb.order, N, len(ts), s0, f, f/pb.law(N), len(runs), sum(r[1] for r in runs),
             sum(r[0] <= f*(1 + 1e-6) for r in runs), label], dict(start=int(s0), times=ts.tolist()))


def main():
    tasks = [(p, N) for p in PROBLEMS for N in NS] + [("Temperature", 256), ("Temperature", 512)]
    out = dict(zip(tasks, parallel_sorted(tasks)))
    write_csv("best.csv", ["problem", "order", "N", "switches used", "first value", "loss", "ratio", "runs", "converged runs",
                           "runs with the best loss", "best start"], [out[t][0] for t in tasks])
    (RESULTS/"best_times.json").write_text(json.dumps({f"{p} {N}": out[p, N][1] for p, N in tasks}, indent=0))


def parallel_sorted(tasks):
    """Long runs first."""
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i][1])
    res = parallel(solve, [tasks[i] for i in order])
    return [res[order.index(i)] for i in range(len(tasks))]


if __name__ == "__main__":
    main()
