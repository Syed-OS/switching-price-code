"""The factor 2.92: loss of the placement rule for x'' = u, constant weight, u* = .3 + .4 t on [0,1], divided by the law, without and with
the shift of the pulses in step 3 of the rule, and the limit of the first of them.

python -m experiments.rule_factor        -> results/rule_factor.csv"""
from .common import *
from switchlaw import beta
from switchlaw.place import pulses
from switchlaw.problems import DoubleIntegrator


def main():
    pb = DoubleIntegrator(weight=lambda t: np.ones(np.shape(t)))
    rows = []
    for n in (4, 8, 16, 32, 64, 128):
        c = pb.density.quantile(np.linspace(0, 1, n + 1))
        rows.append([2*n, *(pb.cost(pulses(pb, c, shift=s).ravel(), 0)[0]/pb.law(2*n) for s in (False, True))])
    x, w = np.polynomial.legendre.leggauss(40)
    u, Z = pb.ustar((x + 1)/2), pb.density.Z
    limit = 1 + np.sum(w/2*(Z**2*u*(1 - u**2)/6/beta(2, u)**.4)**2)/Z**5
    write_csv("rule_factor.csv", ["N", "without step 3", "with step 3"], rows + [["limit", limit, 1]])


if __name__ == "__main__":
    main()
