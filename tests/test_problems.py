"""Cost functions of the five problems: derivatives by differences, values by an independent integration, relaxed solutions."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from experiments.common import PROBLEMS, load
from switchlaw import beta, newton, placement_rule
from switchlaw.problems import DoubleIntegrator
from switchlaw.tracking import gauss

ROD = ("Modes", "Flux", "Temperature")


def times(pb, n, seed=0):
    return np.sort(np.random.default_rng(seed).random(n))*pb.T


@pytest.mark.parametrize("name", [*PROBLEMS, "Double integrator"])
@pytest.mark.parametrize("s0", [0, 1])
def test_gradient_and_hessian(name, s0):
    pb = DoubleIntegrator() if name == "Double integrator" else load(name)
    ts, e = times(pb, 6), 1e-5
    f, g, H = pb.cost(ts, s0)
    up, down = ([pb.cost(ts + sign*e*d, s0) for d in np.eye(6)] for sign in (1, -1))
    assert np.allclose(g, [(a[0] - b[0])/(2*e) for a, b in zip(up, down)], atol=1e-6*max(1, np.abs(g).max()))
    assert np.allclose(H, [(a[1] - b[1])/(2*e) for a, b in zip(up, down)], atol=1e-5*np.abs(H).max())


def simulate(rhs, x, ts, s0, T):
    t = 0.
    for i, b in enumerate(np.r_[ts, T]):
        x = solve_ivp(lambda t, x: rhs(t, x, (s0 + i) % 2), (t, b), x, rtol=1e-11, atol=1e-13).y[:, -1]
        t = b
    return x


SYSTEMS = {
    "Fuller": ([1, 0, 0], lambda t, x, v: [x[1], 2*v - 1, x[0]**2/2]),
    "Inverter": ([0, 0, 0], lambda t, x, v: [2*v - 1 - .026*x[0] - x[1], x[0] - .38*x[1], (x[1] - .7*np.cos(t/3))**2/2]),
    "Modes": ([0, 0, 0, 0], lambda t, x, v: [v, v/2 - np.pi**2*x[1], v/4 - 4*np.pi**2*x[2],
                                             ((x[0] - .5*np.sin(np.pi*t/2))**2 + x[1]**2 + x[2]**2)/2 + .01*v])}


@pytest.mark.parametrize("name", SYSTEMS)
def test_cost_of_differential_equations(name):
    pb, (x0, rhs) = load(name), SYSTEMS[name]
    for seed, s0 in ((1, 0), (2, 1)):
        ts = times(pb, 5, seed)
        assert pb.cost(ts, s0)[0] + pb.Vstar == pytest.approx(simulate(rhs, x0, ts, s0, pb.T)[-1], rel=1e-8)


@pytest.mark.parametrize("name", ["Flux", "Temperature"])
def test_kernel_against_the_sum_over_the_modes(name):
    pb, j = load(name), np.arange(200001.)
    lam, c2 = ((j*np.pi)**2, np.where(j == 0, 1., 2.)) if name == "Flux" else (((j + .5)*np.pi)**2, 2*((j + .5)*np.pi)**2)
    zero = lam == 0
    L, B = lam[~zero], c2[~zero]
    for p, d in ((.9, .05), (.3, .001), (.02, .5), (.5, 0.), (1e-3, 1e-3), (.05, .02)):
        q = p + d
        s = np.sum(B/L**2*(p - 1/L + (np.exp(-L*p) + np.exp(-L*q))/L - np.exp(-L*d)/(2*L) - np.exp(-L*(p + q))/(2*L)))
        s += np.sum(c2[zero])*(p**3/3 + d*p*p/2)
        if name == "Temperature":
            s += 2/(np.pi**2*len(j))*p                                       # modes beyond the last one
        assert float(pb.Phi(np.array(p), np.array(q))) == pytest.approx(s, rel=1e-7)


@pytest.mark.parametrize("name", PROBLEMS)
def test_relaxed_solution_is_a_lower_bound_and_the_law_uses_its_arc(name):
    pb = load(name)
    for seed in range(20):
        assert pb.cost(times(pb, 7, seed), seed % 2)[0] > 0
    t, w = np.polynomial.legendre.leggauss(2000)
    a, b = pb.arc
    t = (a + b)/2 + (b - a)/2*t
    r = (pb.kappa(t)*beta(pb.order, pb.ustar(t)))**(1/(2*pb.order + 1))
    assert np.sum(w*r)*(b - a)/2 == pytest.approx(pb.density.Z, rel=3e-4)


def test_junctions_of_the_problem_modes():
    """The control on the singular arc has to be continuous for the optimality system: psi = 0 there, psi > 0 on the last arc."""
    pb = load("Modes")
    p = lambda t: 1 - t
    jumps = np.r_[pb.u[0], np.diff(pb.u), -pb.u[-1]]
    psi = lambda t: pb.psi0(p(t)) + np.sum(jumps*np.where(pb.tau < 1, _dphi(pb, p(t), 1 - pb.tau), 0))
    a, b = pb.arc
    assert max(abs(psi(t)) for t in np.linspace(a + .05, b - .05, 9)) < 1e-7
    assert psi(a/2) < -1e-6 and psi((1 + b)/2) > 1e-6


def _dphi(pb, p, q):
    """d Phi(p, q)/dp"""
    d = p - q
    return pb.H1(np.array(p)) - np.sign(d)*pb.H1(np.abs(d))/2 - pb.H1(p + q)/2


@pytest.mark.parametrize("name", PROBLEMS)
def test_newton_finds_a_critical_point(name):
    pb = load(name)
    ts, s0 = placement_rule(pb, 12)
    x, f, info = newton(pb.cost, ts, s0, pb.T)
    assert info["ok"] and f < pb.cost(ts, s0)[0]
    assert np.abs(pb.cost(x, s0)[1]).max() < 1e-4*np.abs(pb.cost(ts, s0)[1]).max()


def test_fuller_reaches_the_origin():
    pb = load("Fuller")
    t, w = gauss(np.unique(np.r_[0, pb.tb]))
    v = pb.ustar(t)
    assert np.sum(w*(2*v - 1)) == pytest.approx(0, abs=1e-8) and 1 + np.sum(w*(pb.tb[-1] - t)*(2*v - 1)) == pytest.approx(0, abs=1e-8)
