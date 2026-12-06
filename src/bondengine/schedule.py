"""Coupon schedule generation (stubs, EOM, business-day adjustment)."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
from enum import Enum
from fractions import Fraction
from typing import Tuple

from .dates import BDC, Calendar, add_months
from .daycount import _icma_fraction


class StubRule(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"   # generate backward from maturity; odd first period is short
    LONG_FRONT = "LONG_FRONT"     # generate backward from maturity; odd first period is long
    SHORT_BACK = "SHORT_BACK"     # generate forward from issue; odd last period is short
    LONG_BACK = "LONG_BACK"       # generate forward from issue; odd last period is long


@dataclass(frozen=True)
class Period:
    accr_start: date            # unadjusted accrual start
    accr_end: date              # unadjusted accrual end
    pay_date: date              # business-day adjusted payment date
    regular: bool               # start/end are consecutive points of the notional regular grid
    n_regular: Fraction         # length in units of regular periods (1 for a regular period)


@dataclass(frozen=True)
class Schedule:
    periods: Tuple[Period, ...]
    grid: Tuple[date, ...]      # notional regular dates (sorted, unadjusted), extending past both ends
    freq: int


def build_schedule(issue: date, maturity: date, freq: int, calendar: Calendar, bdc: BDC,
                   stub: StubRule = StubRule.SHORT_FRONT, eom: bool = False) -> Schedule:
    if freq not in (1, 2, 3, 4, 6, 12):
        raise ValueError(f"unsupported frequency {freq}")
    if not issue < maturity:
        raise ValueError(f"issue {issue} must precede maturity {maturity}")
    m = 12 // freq

    if stub in (StubRule.SHORT_FRONT, StubRule.LONG_FRONT):
        pts = []
        k = 0
        while True:
            d = add_months(maturity, -k * m, eom)
            pts.append(d)
            if d <= issue:
                break
            k += 1
        pts.reverse()                                   # ascending, pts[0] <= issue, pts[-1] == maturity
        ends = [p for p in pts if p > issue]
        if pts[0] != issue and stub == StubRule.LONG_FRONT and len(ends) > 1:
            ends = ends[1:]                             # merge odd front stub into the next period
        grid = pts + [add_months(maturity, m, eom)]
    else:
        pts = []
        k = 0
        while True:
            d = add_months(issue, k * m, eom)
            pts.append(d)
            if d >= maturity:
                break
            k += 1
        ends = [p for p in pts[1:] if p < maturity] + [maturity]
        if pts[-1] != maturity and stub == StubRule.LONG_BACK and len(ends) > 1:
            del ends[-2]                                # merge odd back stub into the previous period
        grid = [add_months(issue, -m, eom)] + pts + [add_months(pts[-1], m, eom)]

    grid_t = tuple(grid)
    periods = []
    start = issue
    for end in ends:
        i, j = bisect_left(grid_t, start), bisect_left(grid_t, end)
        regular = (i < len(grid_t) and j < len(grid_t) and grid_t[i] == start
                   and grid_t[j] == end and j - i == 1)
        n = Fraction(1) if regular else _icma_fraction(start, end, grid_t, freq) * freq
        periods.append(Period(start, end, calendar.adjust(end, bdc), regular, n))
        start = end
    return Schedule(tuple(periods), grid_t, freq)
