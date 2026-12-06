from decimal import Decimal as D
import math

import pytest
from hypothesis import given, strategies as st

from bondengine.demand import Order, OrderBook, elasticity_wrt_yield
from bondengine.sample import synthetic_order_book


def test_recovers_true_elasticity_with_calibrated_ci():
    hits = 0
    for seed in range(20):
        b = synthetic_order_book(seed, n_orders=500, true_eta=6.0)
        grid = [D(x) for x in range(90, 111)]
        fit = b.fit_constant_elasticity(grid)
        assert abs(fit["eta"] - 6.0) < 1.0 and fit["r2"] > 0.95
        bs = b.bootstrap_elasticity(grid, n_boot=300, seed=seed)
        assert abs(bs["eta"] - fit["eta"]) < 1e-9          # vectorised and scalar estimators agree
        hits += bs["ci95"][0] <= 6.0 <= bs["ci95"][1]
    # the naive OLS interval under-covers (autocorrelated cumulative curve; measured 3/20), the bootstrap does not
    assert hits >= 15


def test_demand_is_non_increasing_and_elasticity_negative():
    b = synthetic_order_book(3)
    ps = [D(x) for x in range(80, 120)]
    qs = [b.demand(p) for p in ps]
    assert all(a >= c for a, c in zip(qs, qs[1:]))
    assert b.arc_elasticity(D(95), D(105)) < 0


def test_clearing_and_revenue_max_against_brute_force():
    b = OrderBook([Order("a", D(101), D(100)), Order("b", D(100), D(200)), Order("c", D(98), D(300)), Order("d", D(95), D(400))])
    assert b.clearing_price(D(250)) == D(100) and b.clearing_price(D(300)) == D(100) and b.clearing_price(D(301)) == D(98)
    assert b.clearing_price(D(2000)) is None
    p, rev = b.revenue_maximising_price(D(10000))
    brute = max((q * b.demand(q) / 100, q) for q in [D(95), D(98), D(100), D(101)])
    assert (rev, p) == brute
    # capped by offering size: revenue can never exceed price * size
    p2, rev2 = b.revenue_maximising_price(D(100))
    assert rev2 <= p2 * 100 / 100 + 0


def test_unit_elastic_point_maximises_revenue_for_constant_elasticity_demand():
    # Q = P^-eta : revenue P*Q = P^(1-eta). eta>1 -> revenue falls with price -> lowest price wins; eta<1 -> highest wins.
    for eta, expect_low in ((2.0, True), (0.5, False)):
        orders = []
        prev = 0.0
        prices = [90 + i for i in range(21)]
        for p in prices:                                 # cumulative demand at p: 1e6 * p^-eta
            q_at = 1e6 * p ** -eta
            q_next = 1e6 * (p + 1) ** -eta
            orders.append(Order(f"o{p}", D(p), D(f"{(q_at - q_next) if p < prices[-1] else q_at:.9f}")))
        b = OrderBook(orders)
        best, _ = b.revenue_maximising_price(D(10 ** 9))
        assert (best == D(90)) == expect_low


def test_bad_books_rejected():
    with pytest.raises(ValueError):
        OrderBook([Order("x", D(0), D(1)), Order("y", D(100), D(0))])
    with pytest.raises(ValueError):
        OrderBook([Order("a", D(100), D(1))]).fit_constant_elasticity()


def test_elasticity_wrt_yield_sign_and_magnitude():
    e = elasticity_wrt_yield(5.0, 6.0, 0.07, 98.0, 100.0)
    assert e > 0 and abs(e - 5.0 * 6.0 * 0.07 * 100 / 98) < 1e-12
