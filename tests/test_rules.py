"""Placement rule and rounding."""
from itertools import product

import numpy as np
import pytest

from experiments.common import PROBLEMS, load
from switchlaw import placement_rule
from switchlaw.place import pulses, switches
from switchlaw.problems import DoubleIntegrator
from switchlaw.rounding import bounded_rounding, sum_up_rounding


@pytest.mark.parametrize("name", PROBLEMS)
def test_rule_keeps_the_budget(name):
    pb = load(name)
    for N in (9, 16, 33):
        ts, s0 = placement_rule(pb, N)
        assert len(ts) <= N and np.all(np.diff(np.r_[0, ts, pb.T]) > 0) and pb.cost(ts, s0)[0] > 0


def test_rule_attains_the_law():
    pb = DoubleIntegrator()
    err = [pb.cost(*placement_rule(pb, N))[0]/pb.law(N) - 1 for N in (32, 64, 128)]
    assert err[1] < .55*err[0] and err[2] < .55*err[1] and err[2] < .03


@pytest.mark.parametrize("name", ["Modes", "Flux", "Temperature"])
def test_pulses_have_mass_and_centroid_of_the_relaxed_control(name):
    pb = load(name)
    c = pb.density.quantile(np.linspace(0, 1, 8))
    on = pulses(pb, c)
    assert np.all(on[:, 0] >= c[:-1]) and np.all(on[:, 1] <= c[1:])
    for (a, b), l, r in zip(on, c[:-1], c[1:]):
        k = np.unique(np.r_[l, pb.tau[(pb.tau > l) & (pb.tau < r)], r])
        u = pb.u[np.searchsorted(pb.tau, (k[1:] + k[:-1])/2) - 1]
        assert b - a == pytest.approx(np.sum(u*np.diff(k)), rel=1e-9)
        assert (b*b - a*a)/2 == pytest.approx(np.sum(u*np.diff(k**2))/2, rel=1e-9)


def test_switches_merges_intervals():
    ts, s0 = switches([(.2, .5), (.5, .7), (0, .1), (.9, 1)], 1.0)
    assert s0 == 1 and np.allclose(ts, [.1, .2, .7, .9])


def test_bounded_rounding_against_enumeration():
    rng, n, t = np.random.default_rng(0), 11, np.arange(12)/11
    for _ in range(4):
        c = rng.random(n)
        U = lambda x: np.interp(x, t, np.r_[0, np.cumsum(c)/n])
        for N in (1, 2, 4):
            err = lambda v: np.abs(np.cumsum(v - c)).max()/n
            best = min(err(np.array(v)) for v in product((0, 1), repeat=n) if np.count_nonzero(np.diff(v)) <= N)
            ts, s0, eta = bounded_rounding(U, 1.0, n, N)
            v = (s0 + np.searchsorted(ts, (t[1:] + t[:-1])/2)) % 2
            assert len(ts) <= N and eta == pytest.approx(best, abs=1e-12) and err(v) == pytest.approx(best, abs=1e-12)


@pytest.mark.parametrize("name", PROBLEMS)
def test_bound_for_sum_up_rounding(name):
    pb = load(name)
    for n in (30, 101):
        for halved in (False, True):
            ts, s0 = sum_up_rounding(pb.primitive, pb.T, n, halved)
            k = np.r_[0, ts, pb.T]
            V = np.r_[0, np.cumsum(np.diff(k)*((s0 + np.arange(len(ts) + 1)) % 2))]
            assert np.abs(V - pb.primitive(k)).max() <= .51*pb.T/(n - halved)
