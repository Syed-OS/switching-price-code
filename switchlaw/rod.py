"""Test problems with a heated rod (orders 1, 3/4 and 1/4).

    y_t = y_xx  in (0,1),  y(0,.) = 0,  y_x(t,1) = 0,   J(u) = 1/2 int_0^1 |y(t) - f(t)|^2_{L2(0,1)} dt + l0 int_0^1 u dt
    Modes:        source b(x) u(t) with b = e_0 + e_1/2 + e_2/4 and an insulated end x = 0
    Flux:         -y_x(t,0) = u(t)
    Temperature:  y(t,0) = u(t)

There is no discretization of space.  An on-off control is a sum of jumps s_i at the times t_i, and with p_i = 1 - t_i
    J(v) = 1/2 sum_ij s_i s_j Phi(p_i, p_j) + sum_i s_i L(p_i) + const,    Phi(p, q) = int_0^min(p,q) <Y(r), Y(r+|p-q|)> dr,
where Y is the response of the state to a unit step.  With P0(r) = sum_j c_j^2 exp(-lambda_j r) (modes j) one has
    Phi(p, q) = H(p) + H(q) - H(|p-q|)/2 - H(p+q)/2,    H''' = -P0,
and Phi does not change if a quadratic polynomial is added to H.  So only the expansion of P0 for short times is needed:
    P0 = A r^g + R(r),   where R is smooth and O(exp(-c/r)) for the kernels of the heat equation.

The interface of the classes is the same as in problems.py."""
from math import gamma, pi, sin, sqrt

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.integrate import solve_bvp
from scipy.linalg import cho_factor, cho_solve

from .law import Density
from .problems import Problem


def image_sum(r, sign=1, power=0, terms=14):
    """2 sum_n sign^n n^power exp(-n^2/r), n = 1, 2, ..."""
    r = np.maximum(np.asarray(r, float), 1e-300)
    return 2*sum(sign**n*n**power*np.exp(-n*n/r) for n in range(1, terms))


class PiecewisePolynomial:
    """Polynomials on uniform panels of [0, X]; coef[k, i]: coefficient of z^k on panel i, -1 <= z <= 1."""

    def __init__(self, coef, X):
        self.c, self.h, self.n = coef, X/coef.shape[1], coef.shape[1]

    def __call__(self, x):
        x = np.asarray(x, float)
        i = np.minimum((x/self.h).astype(np.int64), self.n - 1)
        z = (x - i*self.h)/self.h*2 - 1
        out = self.c[-1][i]
        for c in self.c[-2::-1]:
            out = out*z + c[i]
        return out


def iterated_integrals(R, X, panels=96, deg=15):
    """First, second and third integral of R from 0, as piecewise polynomials on [0, X]."""
    h = X/panels
    z = np.cos(pi*(np.arange(deg + 1) + .5)/(deg + 1))
    fit = np.linalg.inv(C.chebvander(z, deg))
    coef, end = np.zeros((3, deg + 4, panels)), np.zeros(3)
    for i in range(panels):
        c = fit @ R(h*(i + (z + 1)/2))
        for m in range(3):
            c = C.chebint(c)*h/2
            c[0] += end[m] - C.chebval(-1, c)
            end[m] = C.chebval(1, c)
            p = C.cheb2poly(c)
            coef[m, :len(p), i] = p
    return [PiecewisePolynomial(c, X) for c in coef]


class Rod(Problem):
    """Subclasses define: name, order, A and g (P0 = A r^g + R), R(r), l0, f(t), and kd(rho) = 2 rho <k(rho^2), 1>,
    where k(r) is the state at the time r after a unit impulse; cells: size of the finest mesh for u*."""
    T, cells = 1.0, 1600
    grid = {1: 72, 2: 72, 3: 72, 4: 72, 5: 44, 6: 34}

    def __init__(self):
        A, g = self.A, self.g
        self.kappa0 = A*gamma(g + 1)*sin(pi*(g + 1)/2)        # |k^(i w)|^2 ~ kappa0 |w|^{-2a}
        assert abs(g + 2 - 2*self.order) < 1e-12
        self.lead = -A/((g + 1)*(g + 2)*(g + 3))              # H = lead r^{g+3} - (third integral of R)
        self.I1, self.I2, self.I3 = iterated_integrals(self.R, 2*self.T*(1 + 1e-12))
        self._linear_part()
        self._relax()

    # ---------------------------------------------------------------- kernel
    def H(self, r):
        return self.lead*r**(self.g + 3) - self.I3(r)

    def H1(self, r):
        return self.lead*(self.g + 3)*r**(self.g + 2) - self.I2(r)

    def H2(self, r):
        return self.lead*(self.g + 3)*(self.g + 2)*r**(self.g + 1) - self.I1(r)

    def Phi(self, p, q):
        return self.H(p) + self.H(q) - self.H(np.abs(p - q))/2 - self.H(p + q)/2

    def _linear_part(self, deg=90, nq=160):
        """L(p) = int_0^p psi0 with psi0(p) = l0 - int_0^p <k(r), 1> f(1-p+r) dr, by Chebyshev interpolation in sqrt(p)."""
        x, w = np.polynomial.legendre.leggauss(nq)
        x, w = (x + 1)/2, w/2
        z = np.cos(pi*(np.arange(deg + 1) + .5)/(deg + 1))
        q = (z + 1)/2
        val = [self.l0 - np.sum(s*w*self.kd(s*x)*self.f(1 - s*s + (s*x)**2)) for s in q]
        c = np.linalg.solve(C.chebvander(z, deg), val)
        I = C.chebint(C.chebmul(c, [.5, .5])*2)/2             # dp = 2 q dq
        I[0] -= C.chebval(-1, I)
        dc = C.chebder(c)*2
        self.L = lambda p: C.chebval(2*np.sqrt(p) - 1, I)
        self.psi0 = lambda p: C.chebval(2*np.sqrt(p) - 1, c)
        self.dpsi0 = lambda p: C.chebval(2*np.sqrt(p) - 1, dc)/(2*np.sqrt(p))

    def cost(self, ts, s0):
        ts = np.asarray(ts, float)
        n = len(ts) + 1
        i = np.arange(n)
        s = np.r_[s0, (1 - 2*s0)*(-1.0)**np.arange(n - 1)]    # jumps, the first one at t = 0
        p = 1 - np.r_[0, ts]
        P, Q = p[:, None], p[None, :]
        d, sm, sg = np.abs(P - Q), P + Q, np.sign(P - Q)
        Hp, H1p, H2p = self.H(p), self.H1(p), self.H2(p)
        F = Hp[:, None] + Hp - self.H(d)/2 - self.H(sm)/2
        F1 = H1p[:, None] - sg*self.H1(d)/2 - self.H1(sm)/2   # derivative with respect to the row variable
        d[d == 0] = 1.0                                       # H2 is singular at 0; the diagonal is set below
        H2d, H2s = self.H2(d)/2, self.H2(sm)/2
        F2 = H2p[:, None] - H2d - H2s
        F2[i, i] = H2p - 2*H2s[i, i]
        J = s @ F @ s/2 + s @ self.L(p)
        grad = s*(F1 @ s + self.psi0(p))
        S = np.outer(s, s)
        hess = S*(H2d - H2s)
        hess[i, i] = (S*F2).sum(1) + s*self.dpsi0(p)
        return J - self.V, -grad[1:], hess[1:, 1:]

    def quadratic_form(self, t):
        p = 1 - t
        return -self.V, self.L(p), self.Phi(p[:, None], p[None, :])

    def grid_times(self, N):
        return (np.arange(self.grid[N]) + .5)*self.T/self.grid[N]

    # ---------------------------------------------------------------- relaxed problem
    def _relax(self, levels=4):
        """Galerkin method with piecewise constant controls on meshes that are graded at the junctions; V* is extrapolated."""
        sizes = [self.cells//2**k for k in range(levels - 1, -1, -1)]
        tau = graded_mesh(sizes[0], (0, 1))
        u = np.full(len(tau) - 1, .5)
        u, V = self._solve(tau, u)
        values = []
        for m in sizes[:1] + sizes:
            new = graded_mesh(m, sorted({0., 1., *junctions(tau, u)}))
            u = np.interp((new[1:] + new[:-1])/2, (tau[1:] + tau[:-1])/2, u)
            tau = new
            u, V = self._solve(tau, u)
            values.append(V)
        d1, d2 = values[-2] - values[-3], values[-1] - values[-2]
        if d1 != 0 and 0 < d2/d1 < .6:                        # the differences decrease geometrically
            V += d2*(d2/d1)/(1 - d2/d1)
        self._store(tau, u, V)

    def _store(self, tau, u, V):
        """Relaxed control with the values u on the cells between the points tau, and its cost without 1/2 int f^2."""
        x, w = np.polynomial.legendre.leggauss(200)
        self.V, self.Vstar = V, V + np.sum(w*self.f((x + 1)/2)**2)/4
        self.tau, self.u, h = tau, u, np.diff(tau)
        ends = [0., *junctions(tau, u), 1.]
        self.bang, arcs = [], []
        for a, b in zip(ends[:-1], ends[1:]):
            v = u[(tau[:-1] >= a - 1e-12) & (tau[1:] <= b + 1e-12)]
            if v.max() <= 1e-6 or v.min() >= 1 - 1e-6:
                self.bang.append((a, b, int(v.min() > .5)))
            else:
                arcs.append((a, b))
        (self.arc,) = arcs                                    # one singular arc in the three problems
        w = (self.kappa0*np.maximum(self.beta(u), 0))**(1/(2*self.order + 1))*h
        w[(tau[1:] <= self.arc[0] + 1e-12) | (tau[:-1] >= self.arc[1] - 1e-12)] = 0
        on = (tau >= self.arc[0] - 1e-12) & (tau <= self.arc[1] + 1e-12)
        self.density = Density(tau[on], np.r_[0, np.cumsum(w)][on])
        self._m0, self._m1 = np.r_[0, np.cumsum(u*h)], np.r_[0, np.cumsum(u*np.diff(tau**2)/2)]

    def _solve(self, tau, u):
        """min 1/2 u'Hu + g'u, 0 <= u <= 1, by a projected Newton method."""
        p = 1 - tau
        F = np.zeros((len(p), len(p)))
        F[:-1, :-1] = self.Phi(p[:-1, None], p[None, :-1])
        H = F[:-1, :-1] - F[1:, :-1] - F[:-1, 1:] + F[1:, 1:]
        H = (H + H.T)/2
        g = -np.diff(np.append(self.L(p[:-1]), 0.))
        J = lambda v: v @ H @ v/2 + g @ v
        f = J(u)
        for _ in range(200):
            G = H @ u + g
            free = ~(((u <= 0) & (G > 0)) | ((u >= 1) & (G < 0)))
            if np.max(np.abs(np.where(free, G, 0))/np.diag(H)) < 1e-7:
                break
            Hf = H[np.ix_(free, free)]
            step = np.zeros_like(u)
            step[free] = -cho_solve(cho_factor(Hf + 1e-14*np.diag(np.diag(Hf))), G[free])
            for k in range(50):
                new = np.clip(u + .5**k*step, 0, 1)
                if J(new) < f:
                    break
            else:
                break
            u, f = new, J(new)
        return u, f

    def kappa(self, t):
        return np.full(np.shape(t), self.kappa0)

    def ustar(self, t):
        """Linear interpolation of the cell values, constant at the ends of the arcs."""
        t = np.asarray(t, float)
        a, b = self.arc
        mid = (self.tau[1:] + self.tau[:-1])/2
        on = (mid > a) & (mid < b)
        out = np.interp(t, mid[on], self.u[on])
        for p, q, v in self.bang:
            out = np.where((t >= p) & (t < q), v, out)
        return out

    def primitive(self, t):
        return np.interp(t, self.tau, self._m0)

    def moments(self, c):
        """Exact for the piecewise constant control."""
        k = np.clip(np.searchsorted(self.tau, c, "right") - 1, 0, len(self.u) - 1)
        return np.diff(self.primitive(c)), np.diff(self._m1[k] + self.u[k]*(c**2 - self.tau[k]**2)/2)


def graded_mesh(m, points, width=2e-3, c=.12):
    """m cells on [0,1] whose size is proportional to 1/(1 + c sum_k (|t - s_k| + width)^{-3/4}) for the given points s_k."""
    x = np.linspace(0, 1, 40001)
    r = 1 + c*sum((np.abs(x - s) + width)**-.75 for s in points)
    I = np.r_[0, np.cumsum((r[1:] + r[:-1])/2)]
    t = np.interp(np.linspace(0, I[-1], m + 1), I, x)
    t[0], t[-1] = 0, 1
    return t


def junctions(tau, u, tol=1e-6):
    kind = np.where(u <= tol, 0, np.where(u >= 1 - tol, 2, 1))
    return [float(tau[i + 1]) for i in np.flatnonzero(np.diff(kind))]


class Modes(Rod):
    """Only three modes: xi_j' = -lambda_j xi_j + b_j u, lambda_j = (j pi)^2, an ordinary differential equation of order one.

    u* jumps at the junctions.  The Galerkin method locates them only up to the size of a cell, so its result is only the
    starting point for the optimality system, a boundary value problem with the two junctions as parameters."""
    name, order, l0 = "Modes", 1, .01
    cells = 400
    b, lam = np.array([[1], [1/2], [1/4]]), (np.arange(3)[:, None]*pi)**2
    A, g = float(np.sum(b**2)), 0.

    def R(self, r):
        return np.tensordot(self.b[:, 0]**2, np.expm1(-self.lam.reshape((-1,) + (1,)*np.ndim(r))*np.asarray(r)), 1)

    def kd(self, rho):
        return 2*rho

    def f(self, t):
        return .5*np.sin(pi*t/2)

    def _singular(self, t, x, p):
        """u on the singular arc, from psi'' = 0 with psi = l0 + b.p and p' = lambda p - (xi - f e_0)."""
        return (np.sum(self.b*self.lam**2*p, 0) + .25*pi*np.cos(pi*t/2))/self.A

    def _relax(self):
        super()._relax()
        b, lam, e0 = self.b, self.lam, np.array([[1.], [0], [0]])

        def arcs(tau, z, ends):
            """The three arcs (0,s), (s,e), (e,1), each on 0 < tau < 1: length, t, state xi, adjoint p, control."""
            s, e = ends
            for i, (a, c) in enumerate(((0, s), (s, e), (e, 1))):
                t, x, p = a + (c - a)*tau, z[6*i:6*i + 3], z[6*i + 3:6*i + 6]
                yield c - a, t, x, p, (np.ones_like(t), self._singular(t, x, p), np.zeros_like(t))[i]

        def rhs(tau, z, ends):
            return np.vstack([h*y for h, t, x, p, u in arcs(tau, z, ends) for y in (-lam*x + b*u, lam*p - x + e0*self.f(t))])

        def conditions(z0, z1, ends):
            x, p = z1[:3, None], z1[3:6, None]
            psi = self.l0 + np.sum(b*p), np.sum(b*(lam*p - x + e0*self.f(ends[0])))      # psi = psi' = 0 at the first junction
            return np.r_[z0[:3], z0[6:12] - z1[:6], z0[12:18] - z1[6:12], z1[15:18], psi]

        # state and adjoint for the Galerkin solution
        tau, h = self.tau, np.diff(self.tau)
        E, F = np.exp(-lam*h), np.where(lam > 0, -np.expm1(-lam*h)/np.maximum(lam, 1), h)
        x, p = np.zeros((3, len(tau))), np.zeros((3, len(tau)))
        for i in range(len(h)):
            x[:, i + 1] = E[:, i]*x[:, i] + F[:, i]*b[:, 0]*self.u[i]
        r = x - e0*self.f(tau)
        for i in range(len(h) - 1, -1, -1):
            p[:, i] = E[:, i]*p[:, i + 1] + F[:, i]*(r[:, i] + r[:, i + 1])/2
        s, e = self.arc
        x0 = np.linspace(0, 1, 200)
        z0 = [np.interp(a + (c - a)*x0, tau, y) for a, c in ((0, s), (s, e), (e, 1)) for y in (*x, *p)]
        sol = solve_bvp(rhs, conditions, x0, z0, p=[s, e], tol=1e-11, max_nodes=100000)
        if sol.status:
            raise ArithmeticError(sol.message)
        s, e = sol.p
        n = 1600
        mid = (np.arange(n) + .5)/n
        u = list(arcs(mid, sol.sol(mid), sol.p))[1][4]
        V, (g, w) = 0., np.polynomial.legendre.leggauss(60)
        for k in range(5):
            tau = (k + (g + 1)/2)/5
            V += sum(np.sum(w*(np.sum(x**2, 0)/2 - x[0]*self.f(t) + self.l0*u))*h/10 for h, t, x, p, u in arcs(tau, sol.sol(tau), sol.p))
        self._store(np.r_[0, np.linspace(s, e, n + 1), 1], np.r_[1, u, 0], V)


class Flux(Rod):
    """P0(r) = 1 + 2 sum_j exp(-j^2 pi^2 r) = (pi r)^{-1/2} (1 + 2 sum_n exp(-n^2/r))."""
    name, order, l0 = "Flux", .75, .01
    A, g = 1/sqrt(pi), -.5

    def R(self, r):
        return image_sum(r)/np.sqrt(pi*np.maximum(r, 1e-300))

    kd, f = Modes.kd, Modes.f


class Temperature(Rod):
    """P0(r) = 2 sum_j lambda_j exp(-lambda_j r), lambda_j = ((j + 1/2) pi)^2, is -d/dr of (pi r)^{-1/2} (1 + 2 sum_n (-1)^n exp(-n^2/r))."""
    name, order, l0 = "Temperature", .25, .02
    A, g = .5/sqrt(pi), -1.5

    def R(self, r):
        r = np.maximum(r, 1e-3)
        return image_sum(r, -1)*r**-1.5/(2*sqrt(pi)) - image_sum(r, -1, 2)*r**-2.5/sqrt(pi)

    def kd(self, rho):
        return 2/sqrt(pi)*(1 + image_sum(rho*rho, -1))

    def f(self, t):
        return .6*np.sin(pi*t)
