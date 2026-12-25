"""Second program for the problems Modes, Fuller and Inverter: entries of Table 1, computed from the data printed in the supplement only.

Nothing is imported from the other programs: the state and the cost are propagated with matrix exponentials (Van Loan),
and the lengths of the intervals are optimized with BFGS.
"""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

PI = np.pi
# state equation x' = A x + b u + c, x(0) = x0; observed errors: rows of R applied to (x, cos wt, sin wt); running cost l0; law (Z^(2q+1)/2) N^(-2q);
# the switches of the starting points lie at start(1), start(2), ... before s0 and are equally spaced in (s0, s1)
MODES = dict(A=-PI**2*np.diag([0., 1, 4]), b=[1, .5, .25], c=[0, 0, 0], x0=[0, 0, 0], T=1., R=[[1, 0, 0, 0, -.5], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], w=PI/2,
             l0=.01, q=1, V=5.01798225e-3, Z=.1917, s0=.029, s1=.719, start=lambda k: .029*k)
INVERTER = dict(A=np.array([[-.026, -1], [1, -.38]]), b=[2, 0], c=[-1, 0], x0=[0, 0], T=12., R=[[0, 1, -.7, 0]], w=1/3,
                l0=0., q=2, V=.160417195541, Z=3.4305, s0=2.0630, s1=12., start=lambda k: 2.0630*(1 - np.exp(-k)))
FULLER = dict(A=np.array([[0, 1.], [0, 0]]), b=[0, 2], c=[0, -1], x0=[1, 0], T=4.715195, R=[[1, 0, 0, 0]], w=0.,
              l0=0., q=2, V=.382008773863, Z=.767703899, s0=2.715195, s1=4.715195, start=lambda k: 2.715195*(1 - 4.130**-k))


def ratio(p, N, first, before):
    n = len(p['b'])
    m, T = n + 3, p['T']                                                # extended state (x, cos wt, sin wt, 1)
    R = np.hstack([np.array(p['R'], float), np.zeros((len(p['R']), 1))])
    Q, law = R.T @ R, .5*p['Z']**(2*p['q'] + 1)/N**(2*p['q'])
    mats = []
    for v in (0, 1):
        M = np.zeros((m, m))
        M[:n, :n], M[:n, -1] = p['A'], np.array(p['c'], float) + v*np.array(p['b'], float)
        M[n, n + 1], M[n + 1, n] = -p['w'], p['w']
        mats.append(M)
    vals = [(first + i) % 2 for i in range(N + 1)]

    def cost(q):
        e = np.exp(q - q.max())
        h = T*e/e.sum()
        z, zs, steps, J = np.array([*p['x0'], 1., 0, 1.]), [], [], 0.
        for hi, v in zip(h, vals):
            E = expm(hi*np.block([[-mats[v].T, Q], [np.zeros((m, m)), mats[v]]]))
            P = E[m:, m:]
            G = P.T @ E[:m, m:]
            J += .5*z @ G @ z + p['l0']*v*hi
            zs.append(z)
            steps.append((P, G))
            z = P @ z
            zs.append(z)
        lam, g = np.zeros(m), np.zeros(N + 1)
        for i in range(N, -1, -1):
            z = zs[2*i + 1]
            g[i] = .5*z @ Q @ z + lam @ mats[vals[i]] @ z + p['l0']*vals[i]
            lam = steps[i][0].T @ lam + steps[i][1] @ zs[2*i]
        return (J - p['V'])/law, h*(g - g @ h/T)/law
    best = np.inf
    for shift in np.arange(.1, 1, .2):
        s = np.concatenate([p['start'](np.arange(1, before + 1)), p['s0'] + (p['s1'] - p['s0'])*(np.arange(N - before) + shift)/(N - before + .5)])
        best = min(best, minimize(cost, np.log(np.diff([0, *np.sort(s), T])), jac=True, method='BFGS', options={'maxiter': 300}).fun)
    return best


# the last argument is the number of switches before the singular arc in the starting points
@pytest.mark.parametrize('problem, N, printed, before', [(MODES, 8, 1.074, 0), (MODES, 16, 1.104, 0), (INVERTER, 8, 2.005, 2), (INVERTER, 16, 1.484, 4),
                                                         (FULLER, 8, 2.712, 3), (FULLER, 16, 1.869, 2)])
def test_table_entry(problem, N, printed, before):
    assert min(ratio(problem, N, v, before) for v in (0, 1)) == pytest.approx(printed, abs=1e-3)
