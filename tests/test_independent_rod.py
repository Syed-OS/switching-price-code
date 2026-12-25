"""Second program for the heated rod (Flux and Temperature, orders 3/4 and 1/4): entries of Table 1, computed from the data printed
in the supplement only.  Expansion in eigenfunctions, exact integrals on every interval, tail of the expansion in closed form,
exact gradient, BFGS from several starting points.  Nothing is imported from the other programs."""
import numpy as np
import pytest
from scipy.optimize import minimize

pi = np.pi


class Rod:
    def __init__(s, kind, M=120):
        if kind == 'F':
            j = np.arange(M); s.lam = (pi*j)**2; s.c = np.where(j == 0, 1., 2**.5); s.d = np.where(j == 0, 1., 0.)
            s.A, s.w, s.l0, s.a = .5, pi/2, .01, .75
            s.tail_u = (1/90-np.sum(1/np.arange(1, M)**4.)/pi**4); s.tail_e = 0.          # sum c^2/(2 lam^2)
        else:
            mu = (np.arange(1, M+1)-.5)*pi; s.lam = mu**2; s.c = 2**.5*mu; s.d = 2**.5/mu
            s.A, s.w, s.l0, s.a = .6, pi, .02, .25
            s.tail_u = 0.; s.tail_e = .5-np.sum(1/mu**2)
    def g(s, t): return s.A*np.sin(s.w*t)
    def interval(s, t0, h):
        """coefficients of  int xi^2, int xi g, int E xi, int E g  on an interval, xi = x E + v c phi, E = exp(-lam s), phi = (1-E)/lam"""
        l = s.lam; z = l == 0; L = np.where(z, 1., l); E = np.exp(-l*h)
        i1 = np.where(z, h, -np.expm1(-l*h)/L); i2 = np.where(z, h, -np.expm1(-2*l*h)/(2*L))
        ip = np.where(z, h*h/2, (h-i1)/L); iep = np.where(z, h*h/2, (i1-i2)/L); ipp = np.where(z, h**3/3, (h-2*i1+i2)/L**2)
        # series for small lam*h where differences cancel
        q = (l*h < 1e-2) & ~z
        if q.any():
            x = l*h
            ip = np.where(q, h*h*(1/2-x/6+x*x/24-x**3/120), ip); iep = np.where(q, h*h*(1/2-x/2+7*x*x/24-x**3/8), iep)
            ipp = np.where(q, h**3*(1/3-x/4+7*x*x/60-x**3/24), ipp)
        e0 = np.exp(1j*s.w*t0)
        gE = s.A*np.imag(e0*(np.exp((1j*s.w-l)*h)-1)/(1j*s.w-l)); g1 = s.A*np.imag(e0*(np.exp(1j*s.w*h)-1)/(1j*s.w))
        gs = s.A*np.imag(e0*(np.exp(1j*s.w*h)*(h/(1j*s.w)+1/s.w**2)-1/s.w**2))
        gp = np.where(z, gs, (g1-gE)/L); gg = s.A**2*(h/2-(np.sin(2*s.w*(t0+h))-np.sin(2*s.w*t0))/(4*s.w))
        return E, i1, i2, ip, iep, ipp, gE, g1, gp, gg
    def J(s, times, vals, grad=True):
        T = np.r_[0, times, 1.]; x = np.zeros_like(s.lam); tot = 0.; st = []
        for k, v in enumerate(vals):
            h = T[k+1]-T[k]; E, i1, i2, ip, iep, ipp, gE, g1, gp, gg = s.interval(T[k], h); cv = s.c*v
            tot += .5*np.sum(x*x*i2+2*x*cv*iep+cv*cv*ipp-2*s.d*(x*gE+cv*gp))+.5*gg*(1 if s.tail_e == 0 else np.sum(s.d**2))
            tot += s.l0*v*h+s.tail_u*v*v*h+s.tail_e*(v*v*h-2*v*g1+gg)
            st.append((E, x, cv, i2, iep, gE)); x = x*E+cv*(i1)
        if not grad: return tot
        p = np.zeros_like(x); gr = np.zeros(len(vals)-1)
        for k in range(len(vals)-1, -1, -1):
            E, x, cv, i2, iep, gE = st[k]
            if k < len(vals)-1:
                a, b, t = vals[k], vals[k+1], T[k+1]; psi = s.c@p+s.l0
                gr[k] = (a-b)*psi+s.tail_u*(a*a-b*b)+s.tail_e*((a-s.g(t))**2-(b-s.g(t))**2)
            p = E*p+x*i2+cv*iep-s.d*gE
        return tot, gr


def ratio(kind, N, V, Z, s0, s1, starts):
    r = Rod(kind)
    law, out = .5*Z**(2*r.a + 1)/N**(2*r.a), np.inf
    for i in range(starts):
        vals = [(1 + k + (i % 2 if kind == 'D' else 0)) % 2 for k in range(N + 1)]
        s = s0 + (s1 - s0)*(np.arange(N) + (i + 1)/(starts + 1))/(N + .5)

        def cost(q):
            e = np.exp(q - q.max())
            h = e/e.sum()
            J, g = r.J(np.cumsum(h)[:-1], vals)
            G = np.r_[np.cumsum(g[::-1])[::-1], 0]
            return (J - V)/law, h*(G - h @ G)/law
        out = min(out, minimize(cost, np.log(np.diff(np.r_[0, s, 1])), jac=True, method='BFGS', options=dict(maxiter=400)).fun)
    return out


@pytest.mark.parametrize("kind", "FD")
def test_gradient(kind):
    r, s, v = Rod(kind), np.array([.1, .23, .5, .52, .8]), [1, 0, 1, 0, 1, 0]
    e, g = 1e-5*np.eye(5), r.J(s, v)[1]
    assert np.allclose([(r.J(s + d, v, False) - r.J(s - d, v, False))/2e-5 for d in e], g, atol=1e-7)


@pytest.mark.parametrize("kind, N, printed", [('F', 8, 1.094), ('F', 16, 1.051), ('D', 8, .779), ('D', 16, .856)])
def test_table_entry(kind, N, printed):
    data = dict(F=(7.351417441e-3, .1555, .058, .777), D=(1.818118e-2, .1363, .0002, .803))[kind]       # V*, Z, singular arc
    assert abs(ratio(kind, N, *data, 8) - printed) < 1e-3
