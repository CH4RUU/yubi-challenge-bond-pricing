"""Calendar arithmetic: month addition with end-of-month rule, business-day calendars."""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Iterable


class BDC(str, Enum):
    """Business-day conventions."""
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


def days_in_month(y: int, m: int) -> int:
    return _cal.monthrange(y, m)[1]


def is_eom(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_leap(y: int) -> bool:
    return _cal.isleap(y)


def add_months(d: date, n: int, eom: bool = False) -> date:
    """d + n months. Day clamps to month length; with ``eom`` an end-of-month date stays end-of-month.

    Always compute grid points from a fixed anchor (``add_months(anchor, k*m)``) rather than
    iterating, otherwise a clamp (31 Aug -> 28 Feb) would permanently drift the day-of-month.
    """
    total = d.year * 12 + (d.month - 1) + n
    y, m0 = divmod(total, 12)
    m = m0 + 1
    last = days_in_month(y, m)
    if eom and is_eom(d):
        return date(y, m, last)
    return date(y, m, min(d.day, last))


@dataclass(frozen=True)
class Calendar:
    """Weekend + explicit-holiday calendar. Immutable and hashable (safe to share across threads)."""
    name: str = "WEEKENDS"
    holidays: frozenset = frozenset()

    @staticmethod
    def of(name: str, holidays: Iterable[date]) -> "Calendar":
        return Calendar(name, frozenset(holidays))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def _step(self, d: date, direction: int) -> date:
        for _ in range(400):  # guard against pathological all-holiday calendars
            if self.is_business_day(d):
                return d
            d += timedelta(days=direction)
        raise ValueError(f"calendar {self.name}: no business day within 400 days of {d}")

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc == BDC.UNADJUSTED:
            return d
        if bdc == BDC.FOLLOWING:
            return self._step(d, 1)
        if bdc == BDC.PRECEDING:
            return self._step(d, -1)
        if bdc == BDC.MODIFIED_FOLLOWING:
            r = self._step(d, 1)
            return r if r.month == d.month else self._step(d, -1)
        if bdc == BDC.MODIFIED_PRECEDING:
            r = self._step(d, -1)
            return r if r.month == d.month else self._step(d, 1)
        raise ValueError(f"unknown business-day convention {bdc}")

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        cur = d
        remaining = abs(n)
        while remaining:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur
