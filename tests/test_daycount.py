from datetime import date
from fractions import Fraction

import pytest
from hypothesis import given, strategies as st

from bondengine.daycount import DayCount as DC, year_fraction as yf

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2070, 12, 31))


def test_isda_act_act_reference_example():
    # ISDA 2006 definitions example: 1-Nov-2003 -> 1-May-2004 = 61/365 + 121/366
    assert yf(DC.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1)) == Fraction(61, 365) + Fraction(121, 366)


def test_30_360_variants():
    assert yf(DC.THIRTY_360_BOND, date(2007, 1, 15), date(2007, 1, 30)) == Fraction(15, 360)
    assert yf(DC.THIRTY_360_BOND, date(2007, 1, 15), date(2007, 7, 15)) == Fraction(1, 2)
    assert yf(DC.THIRTY_360_BOND, date(2007, 1, 31), date(2007, 3, 31)) == Fraction(60, 360)
    # US rule: both Feb month-ends -> 30
    assert yf(DC.THIRTY_360_US, date(2007, 2, 28), date(2007, 8, 31)) == Fraction(1, 2)
    # 30E/360 ISDA: Feb termination date not adjusted
    t = date(2008, 2, 29)
    assert yf(DC.THIRTY_E_360_ISDA, date(2007, 8, 31), t, termination=t) == Fraction(179, 360)
    assert yf(DC.THIRTY_E_360_ISDA, date(2007, 8, 31), t, termination=date(2009, 1, 1)) == Fraction(180, 360)
    assert yf(DC.THIRTY_E_360, date(2007, 8, 31), date(2008, 2, 29)) == Fraction(179, 360)


def test_act_conventions():
    assert yf(DC.ACT_360, date(2024, 1, 1), date(2025, 1, 1)) == Fraction(366, 360)
    assert yf(DC.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == Fraction(366, 365)


def test_icma_regular_stub_and_long():
    grid = [date(2020, 1, 15), date(2020, 7, 15), date(2021, 1, 15), date(2021, 7, 15)]
    assert yf(DC.ACT_ACT_ICMA, grid[0], grid[1], grid=grid, freq=2) == Fraction(1, 2)
    assert yf(DC.ACT_ACT_ICMA, grid[0], grid[2], grid=grid, freq=2) == Fraction(1)
    mid = date(2020, 4, 15)
    assert yf(DC.ACT_ACT_ICMA, grid[0], mid, grid=grid, freq=2) == Fraction(91, 2 * 182)
    with pytest.raises(ValueError):
        yf(DC.ACT_ACT_ICMA, date(2019, 1, 1), mid, grid=grid, freq=2)
    with pytest.raises(ValueError):
        yf(DC.ACT_ACT_ICMA, grid[0], mid)


@pytest.mark.parametrize("dc", [d for d in DC if d != DC.ACT_ACT_ICMA])
@given(a=dates, b=dates, c=dates)
def test_additivity_and_monotonic(dc, a, b, c):
    a, b, c = sorted([a, b, c])
    t = c
    x, y, z = (yf(dc, p, q, termination=t) for p, q in ((a, b), (b, c), (a, c)))
    assert x >= 0 and y >= 0
    if dc in (DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA):   # strictly additive conventions
        assert x + y == z
    assert z >= x                                            # never shrinks as the interval grows (30/360 incl.)


@given(a=dates, b=dates)
def test_reversed_dates_rejected(a, b):
    if a != b:
        lo, hi = sorted([a, b])
        with pytest.raises(ValueError):
            yf(DC.ACT_360, hi, lo)
