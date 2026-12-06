from datetime import date
from decimal import Decimal as D, localcontext

import pytest

from bondengine.curve import ZeroCurve, curve_dirty, z_spread
from bondengine.instrument import ValidationError
from bondengine.marketdata import load_curve, load_quotes
from bondengine.pricing import prepare
from conftest import make

V = date(2026, 12, 4)


def row(bid, ask, bond="B", as_of="2026-12-04"):
    return {"bond_id": bond, "bid": bid, "ask": ask, "as_of": as_of}


@pytest.mark.parametrize("r,why", [
    (row("101", "100"), "crossed"), (row("NaN", "100"), "non-finite"), (row("Infinity", "100"), "non-finite"),
    (row("abc", "100"), "not a number"), (row("", ""), "no bid"), (row("0", "0"), "outside bounds"),
    (row("-5", "10"), "outside bounds"), (row("99", "100", as_of="2026-10-01"), "stale"),
    (row("99", "100", as_of="2027-01-01"), "future"), (row("99", "100", as_of="garbage"), "Invalid"),
    (row("99", "100", bond=""), "missing bond_id"), (row("1e400", "1e401"), "outside bounds")])
def test_bad_quotes_quarantined_not_crashing(r, why):
    ql = load_quotes([r], V)
    assert not ql.accepted and len(ql.rejected) == 1 and why.lower() in ql.rejected[0][2].lower()


def test_good_quotes_and_duplicates():
    ql = load_quotes([row("99.5", "99.7"), row("99.5", "99.7"), row("", "100", bond="C")], V)
    assert set(ql.accepted) == {"B", "C"} and ql.accepted["B"].mid == D("99.6") and len(ql.rejected) == 1


def test_curve_validation():
    for bad in [dict(tenors=(D(1), D(1)), rates=(D("0.05"),) * 2), dict(tenors=(D(0), D(1)), rates=(D("0.05"),) * 2),
                dict(tenors=(D(1), D(2)), rates=(D("5"), D("0.05"))), dict(tenors=(), rates=())]:
        with pytest.raises(ValidationError):
            ZeroCurve(**bad)
    with pytest.raises(ValidationError):
        load_curve([{"tenor_years": "x", "zero_rate": "0.05"}])


def test_flat_curve_df_and_interpolation_and_extrapolation():
    c = ZeroCurve((D(1), D(2), D(5)), (D("0.05"),) * 3)
    for t in ("0.25", "1", "1.5", "4", "30"):
        with localcontext() as ctx:
            ctx.prec = 60
            assert abs(c.df(D(t)) - (-D("0.05") * D(t)).exp()) < D("1e-30")
    c2 = ZeroCurve((D(1), D(2)), (D("0.04"), D("0.05")))
    assert c2.df(D(0)) == 1
    # r(t)*t linear between nodes: r(1)*1=0.04, r(2)*2=0.10 -> at 1.5: 0.07 -> DF = exp(-0.07)
    with localcontext() as ctx:
        ctx.prec = 60
        assert abs(c2.df(D("1.5")) - (-D("0.07")).exp()) < D("1e-30")
    assert c2.df(D(10)) < c2.df(D(2)) < c2.df(D(1)) < 1


def test_zspread_roundtrip_and_zero_spread_on_curve_price():
    ts = make(issue_date=date(2024, 1, 15), maturity_date=date(2031, 1, 15), coupon_rate=D("0.07"))
    p = prepare(ts, date(2026, 12, 7))
    c = ZeroCurve((D("0.5"), D(2), D(5), D(10)), (D("0.05"), D("0.055"), D("0.06"), D("0.065")))
    for z in (D("-0.01"), D(0), D("0.0123"), D("0.2")):
        assert abs(z_spread(p, c, curve_dirty(p, c, z)) - z) < D("1e-18")
