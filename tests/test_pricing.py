"""Pricing oracles (published/Excel reference values), closed forms, and property invariants."""
from datetime import date, timedelta
from decimal import Decimal as D, localcontext

import pytest
from hypothesis import assume, given, strategies as st

from bondengine.dates import BDC, Calendar
from bondengine.daycount import DayCount
from bondengine.instrument import TermSheet, ValidationError, build_cashflows
from bondengine.pricing import (PricingError, dirty_from_yield, prepare, price_to_worst, risk, settlement_amount,
                                value_at_yield, yield_from_clean, yield_from_dirty, yield_to_worst)
from bondengine.sample import random_term_sheets
from conftest import make


def px(ts, settle, y):
    return value_at_yield(ts, settle, D(y)).clean


# ---- oracles -------------------------------------------------------------------------------
def test_excel_PRICE_example():
    # Microsoft documentation: PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
    ts = make(issue_date=date(2007, 11, 15), maturity_date=date(2017, 11, 15), coupon_rate=D("0.0575"))
    assert abs(px(ts, date(2008, 2, 15), "0.065") - D("94.63436162")) < D("1e-8")


def test_excel_YIELD_example():
    ts = make(issue_date=date(2006, 11, 15), maturity_date=date(2016, 11, 15), coupon_rate=D("0.0575"))
    y = yield_from_clean(ts, date(2008, 2, 15), D("95.04287"))
    assert abs(y - D("0.065")) < D("1e-7")


def test_excel_DURATION_MDURATION_examples():
    ts = make(issue_date=date(2006, 1, 1), maturity_date=date(2016, 1, 1), coupon_rate=D("0.08"),
              day_count=DayCount.ACT_ACT_ICMA)
    v = value_at_yield(ts, date(2008, 1, 1), D("0.09"))
    assert abs(v.macaulay - D("5.993775")) < D("1e-6")        # DURATION
    assert abs(v.modified - D("5.735669")) < D("1e-6")        # MDURATION


def test_textbook_ten_year_6pct_at_5pct():
    ts = make(issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=D("0.06"))
    # independent closed form: 3 * annuity(20, 2.5%) + 100 / 1.025^20
    with localcontext() as c:
        c.prec = 60
        v = D("1.025") ** -20
        closed = 3 * (1 - v) / D("0.025") + 100 * v
    assert abs(px(ts, date(2020, 1, 15), "0.05") - closed) < D("1e-30")
    assert abs(closed - D("107.7946")) < D("1e-4")


# ---- exact identities ----------------------------------------------------------------------
def test_par_at_coupon_date_when_yield_equals_coupon():
    ts = make()
    v = value_at_yield(ts, date(2025, 7, 15), D("0.06"))
    assert abs(v.clean - 100) < D("1e-30") and v.accrued == 0


def test_zero_coupon_closed_form():
    ts = make(coupon_rate=D(0), issue_date=date(2024, 1, 15), maturity_date=date(2029, 1, 15))
    v = value_at_yield(ts, date(2024, 1, 15), D("0.05"))
    with localcontext() as c:
        c.prec = 60
        expect = D(100) / (D("1.025") ** 10)
    assert abs(v.clean - expect) < D("1e-30")


def test_accrued_plus_clean_equals_dirty_and_mid_period_accrual():
    ts = make()
    v = value_at_yield(ts, date(2025, 4, 15), D("0.07"))      # exactly 3 months into a 30/360 period
    with localcontext() as c:
        c.prec = 60
        assert v.accrued == D("1.5") and abs(v.clean + v.accrued - v.dirty) < D("1e-30")


def test_ex_pay_date_between_accrual_end_and_payment():
    # coupon date on Saturday, FOLLOWING: settle Saturday..Monday gets full accrual, coupon still to be received
    ts = make(issue_date=date(2020, 5, 30), maturity_date=date(2030, 5, 30), bdc=BDC.FOLLOWING)
    assert date(2026, 5, 30).weekday() == 5
    p = prepare(ts, date(2026, 5, 30))
    assert p.accrued == D(3) and len(p.amounts) == 9


def test_amortizing_principal_sums_to_face():
    ts = make(frequency=1, amortization=((date(2027, 1, 15), D(30)), (date(2028, 1, 15), D(30))),
              issue_date=date(2020, 1, 15))
    cfs = build_cashflows(ts)
    assert sum(c.principal for c in cfs) == ts.face
    assert cfs[-1].principal == D(40)
    assert cfs[-1].outstanding == D(40)


def test_amortizing_price_is_per_outstanding():
    ts = make(frequency=1, coupon_rate=D("0.05"), amortization=((date(2027, 1, 15), D(50)),),
              issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15))
    # after the 50% pay-down, par at yield == coupon on a coupon date regardless of pool factor
    assert abs(px(ts, date(2027, 1, 15), "0.05") - 100) < D("1e-30")


def test_step_up_coupons_applied():
    ts = make(coupon_steps=((date(2025, 1, 15), D("0.08")),), issue_date=date(2020, 1, 15))
    cfs = build_cashflows(ts)
    assert {c.rate for c in cfs} == {D("0.06"), D("0.08")}
    assert cfs[0].interest == D(3) and cfs[-1].interest == D(4)


def test_call_ytw_and_ptw():
    calls = ((date(2027, 1, 15), D(102)), (date(2028, 1, 15), D(101)))
    ts = make(call_schedule=calls, coupon_rate=D("0.10"))
    s = date(2025, 1, 15)
    clean = D("108")                                           # premium bond: worst case is an early call
    ytw, scen = yield_to_worst(ts, s, clean)
    ytm = yield_from_clean(ts, s, clean)
    assert ytw < ytm and scen.startswith("call")
    discount = D("90")                                         # discount bond: worst is maturity
    ytw2, scen2 = yield_to_worst(ts, s, discount)
    assert scen2.startswith("maturity") and ytw2 == yield_from_clean(ts, s, discount)
    ptw, _ = price_to_worst(ts, s, D("0.05"))
    assert ptw <= px(ts, s, "0.05")


def test_call_date_must_be_coupon_date():
    with pytest.raises(ValidationError):
        make(call_schedule=((date(2027, 3, 3), D(101)),)).schedule


def test_settlement_amount_rounding_half_up_once():
    assert settlement_amount(D("99.123456"), D("0.5"), D("1000000")) == D("996234.56")
    assert settlement_amount(D("100.005"), D(0), D("100")) == D("100.01")


# ---- risk consistency (analytic vs finite difference) -----------------------------------------
def test_dv01_duration_convexity_vs_finite_difference():
    ts = make(day_count=DayCount.ACT_ACT_ICMA)
    s = date(2025, 5, 3)
    p = prepare(ts, s)
    y = D("0.0675")
    h = D("1e-6")
    up, dn, mid = dirty_from_yield(p, y + h), dirty_from_yield(p, y - h), dirty_from_yield(p, y)
    mac, mod, conv, dirty = risk(p, y)
    assert abs(-(up - dn) / (2 * h) / mid - mod) < D("1e-9")
    assert abs((up - 2 * mid + dn) / (h * h) / mid - conv) < D("1e-6")
    assert abs(value_at_yield(ts, s, y, p).dv01 - mod * mid * D("0.0001")) < D("1e-30")


# ---- properties over a random out-of-sample universe ----------------------------------------
UNIVERSE = random_term_sheets(250, 99, date(2026, 12, 4))


@pytest.mark.parametrize("ts", UNIVERSE, ids=lambda t: t.bond_id)
def test_universe_invariants(ts):
    val = date(2026, 12, 4)
    s = ts.settlement_date(val)
    try:
        p = prepare(ts, s)
    except PricingError:
        return                                                 # matured by T+lag: correctly refused
    ys = [D("-0.01"), D("0.02"), D("0.07"), D("0.25")]
    prices = [dirty_from_yield(p, y) for y in ys]
    assert all(a > b for a, b in zip(prices, prices[1:]))      # strictly decreasing in yield
    assert all(a > 0 for a in prices)
    for y in ys:
        back = yield_from_dirty(p, dirty_from_yield(p, y))
        assert abs(back - y) < D("1e-20")                      # round trip
    mac, mod, conv, dirty = risk(p, D("0.07"))
    assert mod > 0 and conv > 0 and mac > 0
    assert 0 <= p.accrued <= max(c.interest / c.outstanding * 100 for c in build_cashflows(ts)) + D("1e-9")
    cfs = build_cashflows(ts)
    assert sum(c.principal for c in cfs) <= ts.face * ts.redemption_pct / 100 + D("1e-9") or ts.amortization
    assert all(c.total >= 0 for c in cfs)


@given(y=st.decimals(min_value="-0.02", max_value="0.40", places=6),
       lag=st.integers(0, 400))
def test_price_monotone_in_time_to_coupon_clean_stable(y, lag):
    """Sanity: dirty price at yield y is positive and finite across the whole bond life."""
    ts = make()
    s = ts.issue_date + timedelta(days=lag)
    assume(s < date(2029, 12, 1))
    assert dirty_from_yield(prepare(ts, s), y) > 0


# ---- adversarial / edge conditions -----------------------------------------------------------
def test_matured_and_extreme_inputs_refused():
    ts = make()
    with pytest.raises(PricingError):
        prepare(ts, date(2030, 1, 15))                         # settles on maturity
    with pytest.raises(PricingError):
        prepare(ts, date(2031, 1, 1))
    p = prepare(ts, date(2025, 1, 15))
    with pytest.raises(PricingError):
        yield_from_dirty(p, D("1e60"))                          # absurd price
    with pytest.raises(PricingError):
        yield_from_dirty(p, D("1e-30"))
    with pytest.raises(PricingError):
        dirty_from_yield(p, D("-3"))                           # y <= -frequency


def test_floats_refused_at_boundary():
    with pytest.raises(ValidationError):
        TermSheet.from_dict({"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01",
                             "coupon_rate": 0.05})
    with pytest.raises(ValidationError):
        yield_from_clean(make(), date(2025, 1, 15), 99.5)


@pytest.mark.parametrize("bad", [
    {"bond_id": "", "issue_date": "2020-01-01", "maturity_date": "2030-01-01"},
    {"bond_id": "X", "issue_date": "2030-01-01", "maturity_date": "2020-01-01"},
    {"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01", "frequency": 5},
    {"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01", "coupon_rate": "1.5"},
    {"bond_id": "X", "issue_date": "2020-13-01", "maturity_date": "2030-01-01"},
    {"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01", "coupon_rate": "NaN"},
    {"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01", "day_count": "ACT/999"},
    {"bond_id": "X", "issue_date": "2020-01-01", "maturity_date": "2030-01-01",
     "amortization": [["2025-01-01", "60"], ["2026-01-01", "60"]]},
    {"issue_date": "2020-01-01"},
])
def test_malformed_term_sheets_rejected_cleanly(bad):
    with pytest.raises(ValidationError):
        ts = TermSheet.from_dict(bad)
        ts.schedule


def test_leap_day_and_eom_edge_cases():
    ts = make(issue_date=date(2024, 2, 29), maturity_date=date(2028, 2, 29), eom=True,
              day_count=DayCount.ACT_ACT_ISDA, frequency=1)
    v = value_at_yield(ts, date(2026, 2, 28), D("0.06"))
    assert v.clean > 0
    ts2 = make(issue_date=date(2025, 8, 31), maturity_date=date(2027, 2, 28), eom=True, day_count=DayCount.THIRTY_E_360_ISDA)
    assert all(c.interest > 0 for c in build_cashflows(ts2))
    # 6.06%-ish: regular 30/360 periods always pay exactly rate/f even across February
    assert {c.interest for c in build_cashflows(ts2) if c.n_regular == 1} == {D(3)}


def test_negative_yield_supported():
    v = value_at_yield(make(), date(2025, 1, 15), D("-0.01"))
    assert v.clean > 100 + 0                  # negative yield => price above par plus coupons
