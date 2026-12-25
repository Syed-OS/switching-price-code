"""Test problems of order two:  minimize 1/2 int_0^T weight e^2 dt,  where e = e0 + (step response G) * (jumps of v).

Every problem has
  name, order, T, chatters     (chatters: u* switches infinitely often before the singular arc)
  arc                          the singular arc (start, end)
  bang                         the bang arcs [(start, end, value)]
  ustar(t), kappa(t)           relaxed solution and Legendre-Clebsch coefficient
  density                      Z and the limit density of the switches
  primitive(t)                 int_0^t u*
  moments(c)                   int u* dt and int t u* dt over the cells between the points c
  cost(ts, s0)                 loss J(v) - V*, its gradient and its Hessian
  quadratic_form(t)            c, L, Q with loss = c + sum s_i L_i + 1/2 sum s_i s_j Q_ij for jumps s_i at t_i"""
import numpy as np

from .law import Density, beta, law
from .tracking import bang_part, gauss, make_cost, response

X12, W12 = np.polynomial.legendre.leggauss(12)


class Problem:
    chatters = False
    grid = {1: 400, 2: 400, 3: 160, 4: 72, 5: 48, 6: 36}      # cells of the time grid in the exhaustive search

    def beta(self, theta):
        return beta(self.order, theta)

    def law(self, N):
        """Predicted loss."""
        return float(law(self.order, self.density.Z, N))

    def grid_times(self, N):
        return np.arange(1, self.grid[N])*self.T/self.grid[N]

    def primitive(self, t, n=20000):
        """int_0^t u*, interpolated linearly between n points on the singular arc (exact on the bang arcs)."""
        if not hasattr(self, "_table"):
            k = np.unique(np.r_[0, [p[1] for p in self.bang], np.linspace(*self.arc, n + 1)])
            self._table = k, np.r_[0, np.cumsum(self.ustar((k[1:] + k[:-1])/2)*np.diff(k))]
        return np.interp(t, *self._table)

    def moments(self, c):
        """Gauss quadrature, split at the ends of the bang arcs."""
        breaks = [p[1] for p in self.bang]
        m0, m1 = [], []
        for a, b in zip(c[:-1], c[1:]):
            k = np.r_[a, [x for x in breaks if a < x < b], b]
            h = np.diff(k)[:, None]/2
            t = k[:-1, None] + h*(X12 + 1)
            u = self.ustar(t)
            m0.append(np.sum(h*W12*u))
            m1.append(np.sum(h*W12*u*(t - b)) + b*m0[-1])
        return np.array(m0), np.array(m1)


class Tracking(Problem):
    """Common part of Fuller and Inverter: constant weight, bang arcs with the ends tb and the first value
    v0, then exact tracking (e = 0) on the singular arc (tb[-1], T)."""
    order, chatters = 2, True

    def _setup(self, e0, G, g, dg, tb, v0):
        self.e0, self.G, self.tb, self.v0 = e0, G, tb, v0
        ends = np.r_[0, tb]
        self.arc = (tb[-1], self.T)
        self.bang = [(a, b, (v0 + i) % 2) for i, (a, b) in enumerate(zip(ends[:-1], ends[1:]))]
        t, w = gauss(np.unique(np.r_[np.linspace(0, tb[-1], 40), tb]))
        self.Vstar = w @ (e0(t) + response(t, tb[:-1], v0, G))**2/2
        self.cost = make_cost(e0, G, g, dg, tb, v0, self.T)
        self.density = Density.from_functions(2, self.kappa, self.ustar, self.arc)

    def ustar(self, t):
        t = np.asarray(t, float)
        return np.where(t >= self.tb[-1], self.duty(t), (self.v0 + np.searchsorted(self.tb, t, "right")) % 2)

    def kappa(self, t):
        return np.full(np.shape(t), 4.0)

    def quadratic_form(self, t):
        x, w = gauss(np.r_[t, self.T])
        R = np.where(x > t[:, None], self.G(np.maximum(x - t[:, None], 0)), 0.0)
        return w @ self.e0(x)**2/2 - self.Vstar, R @ (w*self.e0(x)), (R*w) @ R.T


class Fuller(Tracking):
    """x1' = x2, x2' = 2v - 1, cost 1/2 int x1^2, horizon: arrival time + 2.

    Optimal synthesis: v switches on the curve x1 = -C x2|x2| with C^4 + C^2/12 = 1/18; the switches
    accumulate geometrically at the arrival time, then v = 1/2."""
    name = "Fuller"
    C = np.sqrt((np.sqrt(33) - 1)/24)

    def __init__(self, x0=(1.0, 0.0), tail=2.0):
        tb, v0 = self.chattering(x0)
        self.T = tb[-1] + tail
        self._setup(lambda t: x0[0] + x0[1]*t - t*t/2, lambda t: t*t, lambda t: 2*t,
                    lambda t: np.full(np.shape(t), 2.0), tb, v0)

    @classmethod
    def chattering(cls, x0, kmax=60):
        """Switching times of the optimal control from x0, until rounding level."""
        C, x, t, ts = cls.C, np.array(x0, float), 0.0, []
        s = v0 = -1.0 if x[0] > -C*x[1]*abs(x[1]) else 1.0
        size = np.hypot(np.sqrt(abs(x[0])), x[1])
        while len(ts) < kmax and np.hypot(np.sqrt(abs(x[0])), x[1]) > 1e-9*size:
            r = np.roots([s/2 + C*s, x[1]*(1 + 2*C), x[0] + C*s*x[1]**2])      # x2 has the sign of s there
            d = np.max(r[np.abs(r.imag) < 1e-9*np.abs(r)].real)
            x = np.array([x[0] + x[1]*d + s*d*d/2, x[1] + s*d])
            t, s = t + d, -s
            ts.append(t)
        return np.array(ts), int(v0 > 0)

    @staticmethod
    def duty(t):
        return np.full(np.shape(t), .5)


class Inverter(Tracking):
    """Two-level inverter with an LC filter; the capacitor voltage y has to follow a sine wave.

    L i' = Vdc (2v - 1) - r i - vC,   C vC' = i - vC/R.
    Units: time sqrt(LC), voltage Vdc, current Vdc sqrt(C/L).  Then i' = 2v - 1 - rho i - y, y' = i - g y with
    rho = r sqrt(C/L), g = sqrt(L/C)/R.  Data: L = 0.5 mH, C = 35 uF, r = 0.1 Ohm, R = 10 Ohm, 400 Hz; one time
    unit is 0.13 ms.  Reference .7 cos(t/3); the supply is switched on at its crest with i = y = 0.

    Cost 1/2 int_0^12 (y - ref)^2.  Once y = ref the duty ratio is (1 + ref'' + (rho+g) ref' + (1+rho g) ref)/2.
    The transient ends with a chattering arc, which is cut after K bang arcs."""
    name, T = "Inverter", 12.0
    RHO, GL, W, AMP = .026, .38, 1/3, .7
    AL = (RHO + GL)/2
    OM = np.sqrt(1 + RHO*GL - AL**2)          # y'' + 2 AL y' + (AL^2 + OM^2) y = 2v - 1
    # first guess for the lengths of the bang arcs: a rough minimization gives the first three; then
    # Fuller's cycle for the duty ratio .71 (the lengths shrink by 9.3 and 2.03 alternately)
    GUESS = 1.109, .583, .318, .0342, .0168, .0018, 8.9e-4, 9e-5

    def __init__(self, K=8):
        tb, self.residual = bang_part(self.error0, lambda t: -self.impulse(t)/2 - self.ref(t, 1),
                                      self.step, self.impulse, self.GUESS[:K], 1)
        self._setup(self.error0, self.step, self.impulse, self.d_impulse, tb, 1)

    def ref(self, t, k=0):
        """k-th derivative of the reference."""
        return self.AMP*self.W**k*np.cos(self.W*t + k*np.pi/2)

    def impulse(self, t):
        """Response of y to a unit impulse in v."""
        return 2*np.exp(-self.AL*t)*np.sin(self.OM*t)/self.OM

    def d_impulse(self, t):
        return 2*np.exp(-self.AL*t)*(np.cos(self.OM*t) - self.AL/self.OM*np.sin(self.OM*t))

    def step(self, t):
        """Response of y to a unit step in v."""
        s = np.cos(self.OM*t) + self.AL/self.OM*np.sin(self.OM*t)
        return 2/(self.AL**2 + self.OM**2)*(1 - np.exp(-self.AL*t)*s)

    def error0(self, t):
        """y - ref for v = 0 (bridge voltage -1)."""
        return -self.step(t)/2 - self.ref(t)

    def duty(self, t):
        return .5 + (self.ref(t, 2) + 2*self.AL*self.ref(t, 1) + (self.AL**2 + self.OM**2)*self.ref(t))/2


class DoubleIntegrator(Problem):
    """x'' = v, cost 1/2 int_0^1 weight(t) (x - x*)^2 dt, where x* is the state of u* = .3 + .4 t.

    The simplest problem of order two without bang arcs; V* = 0 and kappa = weight."""
    name, order, T, arc, bang, Vstar = "Double integrator", 2, 1.0, (0.0, 1.0), [], 0.0

    def __init__(self, weight=lambda t: 1 + t):
        self.kappa = weight
        self.density = Density.from_functions(2, weight, self.ustar, self.arc)

    def ustar(self, t):
        return .3 + .4*np.asarray(t, float)

    def xstar(self, t):
        return .15*t**2 + .2*t**3/3

    def cost(self, ts, s0):
        ts = np.asarray(ts, float)
        t, w = gauss(np.unique(np.r_[0, ts, 1]))
        w = w*self.kappa(t)
        sg, d = (1 - 2*s0)*(-1.0)**np.arange(len(ts)), np.maximum(t[:, None] - ts, 0)
        e = s0*t*t/2 + d**2 @ sg/2 - self.xstar(t)
        D = -sg*d                             # d e / d t_i
        H = (D*w[:, None]).T @ D
        H[np.diag_indices(len(ts))] += sg*((w*e) @ (d > 0))
        return w @ e**2/2, D.T @ (w*e), H
