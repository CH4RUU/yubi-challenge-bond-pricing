"""Day-count conventions. All fractions are exact ``fractions.Fraction`` (no float drift)."""
from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction
from typing import Optional, Sequence

from .dates import is_eom, is_leap


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_BOND = "30/360 BOND"       # ISDA 2006 "30/360 Bond Basis"
    THIRTY_360_US = "30U/360"             # US/NASD, with end-of-February rules
    THIRTY_E_360 = "30E/360"              # Eurobond basis
    THIRTY_E_360_ISDA = "30E/360 ISDA"

    @property
    def is_30_360_family(self) -> bool:
        return self in (DayCount.THIRTY_360_BOND, DayCount.THIRTY_360_US,
                        DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)

    @property
    def regular_period_is_exact(self) -> bool:
        """Bond-market convention: a *regular* coupon period accrues exactly 1/frequency of a year."""
        return self.is_30_360_family or self == DayCount.ACT_ACT_ICMA


def _thirty_360_days(dc: DayCount, d1: date, d2: date, termination: Optional[date]) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dc == DayCount.THIRTY_360_BOND:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    elif dc == DayCount.THIRTY_360_US:
        feb1 = d1.month == 2 and is_eom(d1)
        feb2 = d2.month == 2 and is_eom(d2)
        if feb1 and feb2:
            dd2 = 30
        if feb1:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    elif dc == DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    elif dc == DayCount.THIRTY_E_360_ISDA:
        if is_eom(d1):
            dd1 = 30
        if is_eom(d2) and not (d2 == termination and d2.month == 2):
            dd2 = 30
    else:  # pragma: no cover
        raise ValueError(dc)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _icma_fraction(d1: date, d2: date, grid: Sequence[date], freq: int) -> Fraction:
    """ACT/ACT ICMA over notional regular periods ``grid`` (sorted, unadjusted).

    Sum over notional periods of overlap_days / (freq * period_days). Handles short and long
    stubs uniformly (a long stub is split into its quasi-coupon periods).
    """
    if d2 < d1:
        raise ValueError("d2 < d1")
    if d1 == d2:
        return Fraction(0)
    if d1 < grid[0] or d2 > grid[-1]:
        raise ValueError(f"ICMA grid {grid[0]}..{grid[-1]} does not cover {d1}..{d2}")
    total = Fraction(0)
    for a, b in zip(grid, grid[1:]):
        lo = max(a, d1)
        hi = min(b, d2)
        if hi > lo:
            total += Fraction((hi - lo).days, freq * (b - a).days)
    return total


def year_fraction(dc: DayCount, d1: date, d2: date, *, grid: Optional[Sequence[date]] = None,
                  freq: Optional[int] = None, termination: Optional[date] = None) -> Fraction:
    """Exact year fraction between two dates (d1 <= d2)."""
    if d2 < d1:
        raise ValueError(f"d2 {d2} before d1 {d1}")
    if d1 == d2:
        return Fraction(0)          # also guards 30E/360 ISDA: Feb-EOM d1 -> 30 but termination d2 stays 28 (-2 days)
    if dc == DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc == DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc == DayCount.ACT_ACT_ISDA:
        if d1 == d2:
            return Fraction(0)
        if d1.year == d2.year:
            return Fraction((d2 - d1).days, 366 if is_leap(d1.year) else 365)
        first = Fraction((date(d1.year + 1, 1, 1) - d1).days, 366 if is_leap(d1.year) else 365)
        last = Fraction((d2 - date(d2.year, 1, 1)).days, 366 if is_leap(d2.year) else 365)
        return first + (d2.year - d1.year - 1) + last
    if dc == DayCount.ACT_ACT_ICMA:
        if grid is None or freq is None:
            raise ValueError("ACT/ACT ICMA needs the notional coupon grid and frequency")
        return _icma_fraction(d1, d2, grid, freq)
    return Fraction(_thirty_360_days(dc, d1, d2, termination), 360)
