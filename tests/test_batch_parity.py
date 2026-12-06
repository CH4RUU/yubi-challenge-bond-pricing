"""Float64 NumPy path must agree with the exact Decimal engine (numerical-parity invariant)."""
from datetime import date
from decimal import Decimal as D

import numpy as np
import pytest

from bondengine.batch import BatchPricer
from bondengine.pricing import PricingError, dirty_from_yield, prepare, risk, yield_from_dirty
from bondengine.sample import random_term_sheets

VAL = date(2026, 12, 4)


@pytest.fixture(scope="module")
def universe():
    out = []
    for ts in random_term_sheets(400, 4242, VAL):
        try:
            out.append(prepare(ts, ts.settlement_date(VAL)))
        except PricingError:
            pass
    return out


@pytest.mark.parametrize("y", ["-0.01", "0.03", "0.0725", "0.20"])
def test_price_parity(universe, y):
    b = BatchPricer(universe)
    got = b.dirty(np.full(b.n, float(y)))
    exp = np.array([float(dirty_from_yield(p, D(y))) for p in universe])
    assert np.max(np.abs(got - exp) / exp) < 1e-11            # relative error


def test_risk_parity(universe):
    b = BatchPricer(universe)
    d, mac, mod, conv = b.risk(np.full(b.n, 0.07))
    for i in range(0, b.n, 7):
        em, emod, econv, edirty = risk(universe[i], D("0.07"))
        assert abs(mac[i] - float(em)) < 1e-9 and abs(mod[i] - float(emod)) < 1e-9
        assert abs(conv[i] - float(econv)) < 1e-8 and abs(d[i] - float(edirty)) < 1e-9


def test_batch_yield_solver_matches_exact(universe):
    b = BatchPricer(universe)
    rng = np.random.default_rng(1)
    ys = rng.uniform(0.0, 0.18, b.n)
    clean = b.clean(ys)
    sol = b.solve_yield(clean)
    assert np.max(np.abs(sol - ys)) < 1e-9
    for i in range(0, b.n, 13):
        p = universe[i]
        ex = yield_from_dirty(p, D(float(clean[i])) + p.accrued)
        assert abs(float(ex) - sol[i]) < 1e-8


def test_batch_rejects_unsolvable_price(universe):
    b = BatchPricer(universe)
    with pytest.raises(ValueError):
        b.solve_yield(np.full(b.n, 1e12))


def test_batch_is_bitwise_deterministic(universe):
    b = BatchPricer(universe)
    y = np.full(b.n, 0.0713)
    assert b.dirty(y).tobytes() == BatchPricer(universe).dirty(y).tobytes()
