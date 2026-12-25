"""The placement rule at an end where u* tends to 1: x'' = u, constant weight, u* = 1 - .9 t^4 on [0,1].

In the first cell the shift of step 3 moves the pulse out of the cell. The addition of Section S1 puts f = 0 at both ends of such a cell.
Loss of the rule with this addition, divided by the law.

python -m experiments.rule_ends        -> results/rule_ends.csv"""
from scipy.integrate import quad
from scipy.optimize import brentq

from .common import *
from switchlaw import beta

U = [np.polynomial.Polynomial([1, 0, 0, 0, -.9])]                    # u* and its primitives
U += [U[0].integ(), U[0].integ(2)]
FIRST = np.polynomial.Polynomial([0, 1, 0, 0, 0, -.9]).integ()       # primitive of t u*(t)
X, W = np.polynomial.legendre.leggauss(12)


def density(t):
    return beta(2, U[0](t))**.2


def cells(n):
    """End points of n cells with the same integral of the density, and the integral Z over [0,1]."""
    grid = np.linspace(0, 1, 65)
    part = [quad(density, a, b, epsabs=1e-12, epsrel=1e-10)[0] for a, b in zip(grid, grid[1:])]
    cum = np.r_[0, np.cumsum(part)]
    c = np.linspace(0, 1, n + 1)
    for j in range(1, n):
        s = cum[-1]*j/n
        k = np.searchsorted(cum, s) - 1
        c[j] = brentq(lambda t: cum[k] + quad(density, grid[k], t, epsabs=1e-12, epsrel=1e-10)[0] - s, grid[k], grid[k + 1], xtol=1e-15)
    return c, cum[-1]


def rule(c):
    """Pulses (start, end) of the rule, and the numbers of the cells whose ends were changed."""
    mass, theta = np.diff(U[1](c)), U[0](c)
    f = np.zeros(len(c))
    f[1:-1] = theta[1:-1]*(1 - theta[1:-1]**2)/24*((c[2:] - c[:-2])/2)**2
    changed = []
    while True:
        centre = (np.diff(FIRST(c)) - np.diff(f))/mass
        start, end = centre - mass/2, centre + mass/2
        bad = np.flatnonzero((start < c[:-1] - 1e-15) | (end > c[1:] + 1e-15))
        if len(bad) == 0:
            return start, end, changed
        changed += list(bad)
        f[bad] = f[bad + 1] = 0


def loss(start, end):
    """1/2 int F^2 for F'' = v - u*, F(0) = F'(0) = 0; F is a polynomial between two switches."""
    knots = np.r_[0, np.stack([start, end], 1).ravel(), 1]
    F = G = total = 0.
    for i, (a, b) in enumerate(zip(knots, knots[1:])):
        v = i % 2
        t = a + (b - a)*np.r_[(X + 1)/2, 1]
        value = F + G*(t - a) + v*(t - a)**2/2 - (U[2](t) - U[2](a) - U[1](a)*(t - a))
        total += (b - a)/4*np.sum(W*value[:-1]**2)
        F, G = value[-1], G + v*(b - a) - (U[1](b) - U[1](a))
    return total


def main():
    rows = []
    for n in (32, 128, 512):
        c, Z = cells(n)
        start, end, changed = rule(c)
        rows.append([n, 2*n, len(changed), loss(start, end)/(Z**5/2/(2*n)**4)])
    write_csv("rule_ends.csv", ["pulses", "N", "cells with a pulse that did not fit", "loss / law"], rows)


if __name__ == "__main__":
    main()
