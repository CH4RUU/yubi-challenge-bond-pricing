"""Term sheet model + validation + cash-flow construction.

All monetary quantities are ``Decimal``; floats are rejected at the boundary so binary
rounding noise can never leak into the reference engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from typing import Any, Dict, Mapping, Optional, Tuple

from .dates import BDC, Calendar
from .daycount import DayCount, year_fraction
from .schedule import Schedule, StubRule, build_schedule


class ValidationError(ValueError):
    """Raised for malformed term sheets / market data. Carries all problems found, not just the first."""

    def __init__(self, problems):
        self.problems = list(problems) if not isinstance(problems, str) else [problems]
        super().__init__("; ".join(self.problems))


def D(x: Any) -> Decimal:
    """Strict Decimal conversion: floats are refused (they are binary approximations)."""
    if isinstance(x, float):
        raise ValidationError(f"float {x!r} refused; pass str/int/Decimal")
    d = Decimal(x) if not isinstance(x, Decimal) else x
    if not d.is_finite():
        raise ValidationError(f"non-finite number {x!r}")
    return d


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Decimal(0)                     # annual nominal, e.g. 0.0575
    frequency: int = 2                                    # coupons (and yield compounding) per year
    day_count: DayCount = DayCount.THIRTY_360_BOND
    bdc: BDC = BDC.MODIFIED_FOLLOWING
    calendar: Calendar = Calendar()
    eom: bool = False
    stub: StubRule = StubRule.SHORT_FRONT
    face: Decimal = Decimal(100)
    currency: str = "INR"
    redemption_pct: Decimal = Decimal(100)                # % of outstanding repaid at maturity
    settlement_lag: int = 1                               # business days (T+n)
    coupon_steps: Tuple[Tuple[date, Decimal], ...] = ()   # (effective_from, rate): step-up/down
    amortization: Tuple[Tuple[date, Decimal], ...] = ()   # (coupon date, % of ORIGINAL face repaid)
    call_schedule: Tuple[Tuple[date, Decimal], ...] = ()  # (coupon date, call price per 100)

    def __post_init__(self):
        probs = []
        if not self.bond_id:
            probs.append("bond_id empty")
        if not self.issue_date < self.maturity_date:
            probs.append("issue_date must be before maturity_date")
        if self.frequency not in (1, 2, 3, 4, 6, 12):
            probs.append(f"frequency {self.frequency} unsupported")
        if self.coupon_rate < 0 or self.coupon_rate > 1:
            probs.append("coupon_rate must be within [0, 1]")
        if self.face <= 0:
            probs.append("face must be positive")
        if self.redemption_pct <= 0:
            probs.append("redemption_pct must be positive")
        if not 0 <= self.settlement_lag <= 10:
            probs.append("settlement_lag out of range")
        for d, r in self.coupon_steps:
            if r < 0 or r > 1:
                probs.append(f"coupon step {d} rate out of range")
        if self.amortization and sum((p for _, p in self.amortization), Decimal(0)) >= 100:
            probs.append("amortization percentages must sum to < 100 (remainder redeems at maturity)")
        if probs:
            raise ValidationError(probs)

    @cached_property
    def schedule(self) -> Schedule:
        s = build_schedule(self.issue_date, self.maturity_date, self.frequency, self.calendar,
                           self.bdc, self.stub, self.eom)
        ends = {p.accr_end for p in s.periods}
        probs = []
        for d, p in self.amortization:
            if d not in ends or d >= self.maturity_date:
                probs.append(f"amortization date {d} must be a coupon date before maturity")
            if p <= 0:
                probs.append(f"amortization pct at {d} must be positive")
        for d, px in self.call_schedule:
            if d not in ends or d >= self.maturity_date:
                probs.append(f"call date {d} must be a coupon date before maturity")
            if px <= 0:
                probs.append(f"call price at {d} must be positive")
        if probs:
            raise ValidationError(probs)
        return s

    def __getstate__(self):
        """Drop the memoised schedule when pickling: rebuilding is cheaper than shipping it between processes."""
        st = dict(self.__dict__)
        st.pop("schedule", None)
        return st

    def rate_at(self, d: date) -> Decimal:
        rate = self.coupon_rate
        for eff, r in sorted(self.coupon_steps):
            if eff <= d:
                rate = r
        return rate

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.add_business_days(trade_date, self.settlement_lag)

    # ---- parsing -------------------------------------------------------------------------
    @staticmethod
    def from_dict(o: Mapping[str, Any], calendars: Optional[Mapping[str, Calendar]] = None) -> "TermSheet":
        try:
            cal_name = o.get("calendar", "WEEKENDS")
            cal = (calendars or {}).get(cal_name, Calendar(cal_name)) if cal_name != "WEEKENDS" else Calendar()
            kw: Dict[str, Any] = dict(
                bond_id=str(o["bond_id"]),
                issue_date=date.fromisoformat(o["issue_date"]),
                maturity_date=date.fromisoformat(o["maturity_date"]),
                coupon_rate=D(o.get("coupon_rate", "0")),
                frequency=int(o.get("frequency", 2)),
                day_count=DayCount(o.get("day_count", DayCount.THIRTY_360_BOND.value)),
                bdc=BDC(o.get("bdc", BDC.MODIFIED_FOLLOWING.value)),
                calendar=cal,
                eom=bool(o.get("eom", False)),
                stub=StubRule(o.get("stub", StubRule.SHORT_FRONT.value)),
                face=D(o.get("face", "100")),
                currency=str(o.get("currency", "INR")),
                redemption_pct=D(o.get("redemption_pct", "100")),
                settlement_lag=int(o.get("settlement_lag", 1)),
                coupon_steps=tuple((date.fromisoformat(a), D(b)) for a, b in o.get("coupon_steps", [])),
                amortization=tuple((date.fromisoformat(a), D(b)) for a, b in o.get("amortization", [])),
                call_schedule=tuple((date.fromisoformat(a), D(b)) for a, b in o.get("call_schedule", [])),
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as e:
            if isinstance(e, ValidationError):
                raise
            raise ValidationError(f"bad term sheet {o.get('bond_id', '?')}: {type(e).__name__}: {e}") from e
        return TermSheet(**kw)


@dataclass(frozen=True)
class CashFlow:
    accr_start: date
    accr_end: date
    pay_date: date
    outstanding: Decimal        # principal outstanding at start of period (currency units)
    rate: Decimal
    dcf: Fraction               # full-period day-count fraction used for the coupon
    n_regular: Fraction         # period length in regular periods (discounting exponent step)
    interest: Decimal
    principal: Decimal

    @property
    def total(self) -> Decimal:
        return self.interest + self.principal


def _frac_to_dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def period_dcf(ts: TermSheet, p) -> Fraction:
    """Day-count fraction of an entire accrual period under the bond's convention."""
    if p.regular and ts.day_count.regular_period_is_exact:
        return Fraction(1, ts.frequency)
    s = ts.schedule
    return year_fraction(ts.day_count, p.accr_start, p.accr_end, grid=s.grid, freq=s.freq,
                         termination=ts.maturity_date)


def build_cashflows(ts: TermSheet, terminate: Optional[Tuple[date, Decimal]] = None) -> Tuple[CashFlow, ...]:
    """Cash flows to maturity, or to an early redemption ``(date, price per 100)`` (call scenarios)."""
    amort = {d: p for d, p in ts.amortization}
    out = []
    outstanding = ts.face
    periods = ts.schedule.periods
    for idx, p in enumerate(periods):
        rate = ts.rate_at(p.accr_start)
        dcf = period_dcf(ts, p)
        interest = outstanding * rate * _frac_to_dec(dcf)
        last = idx == len(periods) - 1
        if terminate is not None and p.accr_end == terminate[0]:
            principal = outstanding * terminate[1] / Decimal(100)
            out.append(CashFlow(p.accr_start, p.accr_end, p.pay_date, outstanding, rate, dcf,
                                p.n_regular, interest, principal))
            return tuple(out)
        if last:
            principal = outstanding * ts.redemption_pct / Decimal(100)
        elif p.accr_end in amort:
            principal = min(ts.face * amort[p.accr_end] / Decimal(100), outstanding)
        else:
            principal = Decimal(0)
        out.append(CashFlow(p.accr_start, p.accr_end, p.pay_date, outstanding, rate, dcf,
                            p.n_regular, interest, principal))
        if not last:
            outstanding -= principal
    if terminate is not None:
        raise ValidationError(f"termination date {terminate[0]} is not a coupon date")
    return tuple(out)
