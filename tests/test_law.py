import mpmath as mp
import numpy as np
import pytest
from switchlaw import beta, best_number, law, price_law


def direct(a, th, K=200000):
    k = np.arange(1, K + 1)
    tail = K**(-(2*a + 1))/(2*a + 1)/2*2                  # mean of 2 sin^2 is 1
    return np.pi**(-(2*a + 2))*(2*np.sum(np.sin(np.pi*k*th)**2/k**(2*a + 2)) + tail)


def test_check_values():
    assert beta(1, .5) == pytest.approx(1/48, rel=1e-14)
    assert beta(2, .5) == pytest.approx(1/480, rel=1e-14)
    assert beta(3, .5) == pytest.approx(2.10813e-4, rel=1e-5)
    th = np.linspace(0, 1, 11)
    assert np.allclose(beta(1, th), th**2*(1 - th)**2/3, rtol=1e-13, atol=1e-17)
    assert np.allclose(beta(2, th), th**2*(1 - th)**2*(1 + 2*th - 2*th**2)/45, rtol=1e-13, atol=1e-17)


@pytest.mark.parametrize("a", [.25, .5, .75, 1.3, 1.5, 2.2, 2.5, 3.7])
def test_real_order_against_direct_sum_and_polylog(a):
    for th in (.5, .31, .07, .93):
        s = 2*mp.mpf(a) + 2
        exact = (mp.zeta(s) - mp.re(mp.polylog(s, mp.expjpi(2*mp.mpf(th)))))/mp.pi**s
        assert beta(a, th) == pytest.approx(float(exact), rel=1e-12)
        assert beta(a, th) == pytest.approx(direct(a, th), rel=1e-5)


def test_real_order_is_continuous_at_special_orders():
    for a in (.5, 1, 1.5, 2, 2.5, 3):
        for th in (.4, .05):
            for e in (1e-6, 1e-7, 1e-9):
                assert beta(a + e, th) == pytest.approx(float(beta(a, th)), rel=2e-5)


def test_price_formulas_minimize_law_plus_price():
    for a in (.75, 1, 2):
        Z, alpha = 1.7, 1e-7
        N = np.geomspace(1, 1e4, 400001)
        J = law(a, Z, N) + alpha*N
        assert N[J.argmin()] == pytest.approx(best_number(a, Z, alpha), rel=1e-3)
        assert J.min() == pytest.approx(price_law(a, Z, alpha), rel=1e-6)
