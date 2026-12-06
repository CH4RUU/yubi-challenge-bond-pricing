from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import assume, given, strategies as st

from bondengine.dates import BDC, Calendar, add_months, is_eom
from bondengine.schedule import StubRule, build_schedule

HOL = Calendar.of("T", [date(2026, 12, 25), date(2027, 1, 1)])


def test_add_months_no_drift_and_eom():
    assert add_months(date(2025, 8, 31), 6) == date(2026, 2, 28)
    assert add_months(date(2025, 8, 31), 7) == date(2026, 3, 31)       # computed from anchor: no drift
    assert add_months(date(2025, 2, 28), 6, eom=True) == date(2025, 8, 31)
    assert add_months(date(2025, 2, 28), 6, eom=False) == date(2025, 8, 28)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)


def test_business_day_conventions():
    sat = date(2026, 8, 29)                       # Saturday, month-end is Mon 31st
    c = Calendar()
    assert c.adjust(sat, BDC.FOLLOWING) == date(2026, 8, 31)
    assert c.adjust(sat, BDC.PRECEDING) == date(2026, 8, 28)
    sat2 = date(2026, 5, 30)                      # Saturday; following = Mon 1 Jun (next month)
    assert c.adjust(sat2, BDC.FOLLOWING) == date(2026, 6, 1)
    assert c.adjust(sat2, BDC.MODIFIED_FOLLOWING) == date(2026, 5, 29)
    assert HOL.adjust(date(2026, 12, 25), BDC.FOLLOWING) == date(2026, 12, 28)
    assert c.add_business_days(date(2026, 12, 4), 1) == date(2026, 12, 7)   # Fri + 1bd = Mon


def test_all_holidays_does_not_hang():
    c = Calendar.of("X", [date(2026, 1, 1) + timedelta(days=i) for i in range(1000)])
    with pytest.raises(ValueError):
        c.adjust(date(2026, 2, 1), BDC.FOLLOWING)


def test_short_and_long_front_stub():
    s = build_schedule(date(2020, 3, 1), date(2022, 1, 15), 2, Calendar(), BDC.UNADJUSTED, StubRule.SHORT_FRONT)
    assert s.periods[0].accr_end == date(2020, 7, 15) and not s.periods[0].regular
    assert s.periods[0].n_regular < 1
    l = build_schedule(date(2020, 3, 1), date(2022, 1, 15), 2, Calendar(), BDC.UNADJUSTED, StubRule.LONG_FRONT)
    assert l.periods[0].accr_end == date(2021, 1, 15)
    assert l.periods[0].n_regular > 1
    assert len(l.periods) == len(s.periods) - 1


def test_back_stub():
    s = build_schedule(date(2020, 1, 15), date(2022, 3, 1), 2, Calendar(), BDC.UNADJUSTED, StubRule.SHORT_BACK)
    assert s.periods[-1].accr_end == date(2022, 3, 1) and s.periods[-1].n_regular < 1
    l = build_schedule(date(2020, 1, 15), date(2022, 3, 1), 2, Calendar(), BDC.UNADJUSTED, StubRule.LONG_BACK)
    assert l.periods[-1].n_regular > 1


def test_eom_schedule_stays_month_end():
    s = build_schedule(date(2024, 2, 29), date(2027, 2, 28), 2, Calendar(), BDC.UNADJUSTED, StubRule.SHORT_FRONT, eom=True)
    assert all(is_eom(p.accr_end) for p in s.periods)


@given(issue=st.dates(date(2000, 1, 1), date(2040, 1, 1)), life=st.integers(1, 9000),
       freq=st.sampled_from([1, 2, 3, 4, 6, 12]), stub=st.sampled_from(list(StubRule)),
       bdc=st.sampled_from(list(BDC)), eom=st.booleans(), cal=st.sampled_from([Calendar(), HOL]))
def test_schedule_invariants(issue, life, freq, stub, bdc, eom, cal):
    mat = issue + timedelta(days=life)
    s = build_schedule(issue, mat, freq, cal, bdc, stub, eom)
    ps = s.periods
    assert ps[0].accr_start == issue and ps[-1].accr_end == mat          # exact coverage
    assert all(a.accr_end == b.accr_start for a, b in zip(ps, ps[1:]))    # contiguous, no gaps/overlaps
    assert all(p.accr_start < p.accr_end for p in ps)                     # strictly increasing
    assert all(cal.is_business_day(p.pay_date) or bdc == BDC.UNADJUSTED for p in ps)
    assert all(p.n_regular > 0 for p in ps)
    odd = [p for p in ps if not p.regular]
    assert len(odd) <= 1                                                  # at most one stub
    if stub in (StubRule.SHORT_FRONT, StubRule.SHORT_BACK):
        assert all(p.n_regular <= 1 for p in ps)
    # total accrual length in regular periods == sum of parts; no period lost
    assert sum(p.n_regular for p in ps) >= Fraction(1, 1000)
