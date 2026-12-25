"""The law  N^{2a} (V_N - V*) -> Z^{2a+1}/2  with  Z = int (kappa beta_a(u*))^{1/(2a+1)} dt."""
from functools import lru_cache
from math import factorial, gamma, pi

import mpmath as mp
import numpy as np
from numpy.polynomial import polynomial as P

GX, GW = np.polynomial.legendre.leggauss(8)


@lru_cache(None)
def bernoulli_poly(m):
    """Coefficients (increasing powers) of the Bernoulli polynomial B_m."""
    return np.array([float(mp.binomial(m, k)*mp.bernoulli(m - k)) for k in range(m + 1)])


@lru_cache(None)
def _series(s):
    """zeta(s) - Re Li_s(e^{ix}) = lead(x) - sum_n c_n x^{2n} for 0 < x < 2 pi; returns (c, logarithm?, factor)."""
    m = round(s)
    log_case = m % 2 == 1 and abs(s - m) < 1e-8
    c = [0.0] + [0.0 if log_case and 2*n == m - 1 else float((-1)**n*mp.zeta(s - 2*n)/mp.factorial(2*n))
                 for n in range(1, 40)]
    if log_case:                              # odd s: the pole of zeta cancels a pole of Gamma
        return np.array(c), True, (-1)**((m - 1)//2)/factorial(m - 1)
    cos = np.cos(pi*s/2) if m % 2 == 0 else -(-1)**((m - 1)//2)*np.sin(pi*(s - m)/2)
    return np.array(c), False, pi/(2*gamma(s)*cos)


def beta(a, theta):
    """beta_a(theta) = 2 pi^{-(2a+2)} sum_k sin^2(pi k theta)/k^{2a+2}, for every real a > 0."""
    th = np.clip(np.asarray(theta, float), 0, 1)
    th = np.minimum(th, 1 - th)
    if float(a).is_integer():                 # a polynomial
        q = int(a)
        b = bernoulli_poly(2*q + 2).copy()
        b[0] = 0.0
        return 2.0**(2*q + 1)/factorial(2*q + 2)*np.abs(P.polyval(th, b))
    s = 2*a + 2
    c, log_case, f = _series(float(s))
    x = 2*pi*th
    if log_case:
        h = sum(1/k for k in range(1, round(s)))
        lead = -f*x**(s - 1)*(h - np.log(np.where(x > 0, x, 1.0)))
    else:
        lead = -f*x**(s - 1)
    return pi**(-s)*(lead - P.polyval(x*x, c))


def law(a, Z, N):
    """Predicted loss with N switches."""
    return Z**(2*a + 1)/2*np.asarray(N, float)**(-2.0*a)


def best_number(a, Z, alpha):
    """Predicted optimal number of switches if every switch has the price alpha."""
    return (a/alpha)**(1/(2*a + 1))*Z


def price_law(a, Z, alpha):
    """Predicted additional cost (loss and price) for the optimal number of switches."""
    return (1 + 1/(2*a))*a**(1/(2*a + 1))*Z*alpha**(2*a/(2*a + 1))


class Density:
    """Z and the limit density rho of the switches, for one singular arc.

    knots: increasing times that cover the arc; mass: int (kappa beta_a(u*))^{1/(2a+1)} up to these times."""

    def __init__(self, knots, mass):
        self.knots, self.mass, self.Z = knots, mass, float(mass[-1])

    @classmethod
    def from_functions(cls, order, kappa, ustar, arc, panels=800):
        """For problems with a formula for u*; the panels are refined towards the ends of the arc."""
        a, b = arc
        t = a + (b - a)*(1 - np.cos(np.linspace(0, pi, panels + 1)))/2
        h = np.diff(t)
        x = t[:-1, None] + h[:, None]*(GX + 1)/2
        r = (kappa(x)*beta(order, ustar(x)))**(1/(2*order + 1))
        return cls(t, np.r_[0, np.cumsum((r @ GW)*h/2)])

    def quantile(self, s):
        """Time before which the fraction s of the switches lies."""
        return np.interp(np.asarray(s)*self.Z, self.mass, self.knots)

    def fraction(self, t):
        """Fraction of the switches before the time t."""
        return np.interp(t, self.knots, self.mass)/self.Z
