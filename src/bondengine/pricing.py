"""Reference (exact-decimal) pricing engine.

Street / ICMA convention. For a settlement date inside coupon period j with accrued fraction
``frac`` (day-count based), cash flow i >= j is discounted by

        (1 + y/f) ** e_i,   e_j = n_j * (1 - frac),   e_i = e_{i-1} + n_i

where ``n`` is the period length in *regular* periods (1 for regular periods, <1 / >1 for short /
long stubs). For regular periods this is exactly the Excel PRICE / ISMA formula (w = DSC/E).
Everything runs in 50-digit Decimal; day-count fractions are exact Fractions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

from .daycount import year_fraction
from .instrument import CashFlow, TermSheet, ValidationError, build_cashflows, period_dcf

PREC = 40
ONE = Decimal(1)
HUNDRED = Decimal(100)
BP = Decimal("0.0001")


class PricingError(ArithmeticError):
    """Price outside the solvable range, bond matured, etc."""


def _dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


class Compact(NamedTuple):
    freq: int
    exponents: Tuple[float, ...]
    amounts: Tuple[float, ...]
    accrued: float

    @property
    def n(self) -> int:
        return len(self.amounts)


@dataclass(frozen=True)
class Prepared:
    """Cash flows resolved against a settlement date. Immutable => safe to share across threads."""
    bond_id: str
    settle: date
    freq: int
    exponents: Tuple[Decimal, ...]       # e_i in regular periods
    amounts: Tuple[Decimal, ...]         # cash per 100 of *outstanding at settlement*
    pay_dates: Tuple[date, ...]
    accrued: Decimal                     # per 100 outstanding
    outstanding: Decimal                 # currency units outstanding at settlement
    first_coupon_accrual_frac: Fraction

    @property
    def n(self) -> int:
        return len(self.amounts)

    def compact(self) -> "Compact":
        """Float-only, cheap-to-pickle form for the batch path / multiprocessing."""
        return Compact(self.freq, tuple(float(e) for e in self.exponents),
                       tuple(float(a) for a in self.amounts), float(self.accrued))

    @cached_property
    def _fa(self) -> Tuple[float, ...]:
        return tuple(float(a) for a in self.amounts)

    @cached_property
    def _fe(self) -> Tuple[float, ...]:
        return tuple(float(e) for e in self.exponents)


def prepare(ts: TermSheet, settle: date, terminate: Optional[Tuple[date, Decimal]] = None) -> Prepared:
    with localcontext() as ctx:
        ctx.prec = PREC
        cfs = build_cashflows(ts, terminate)
        j = next((i for i, c in enumerate(cfs) if c.pay_date > settle), None)
        if j is None:
            raise PricingError(f"{ts.bond_id}: settlement {settle} is on/after final payment {cfs[-1].pay_date}")
        cur = cfs[j]
        sched = ts.schedule
        if settle <= cur.accr_start:
            frac = Fraction(0)
        elif settle >= cur.accr_end:
            frac = Fraction(1)
        else:
            frac = year_fraction(ts.day_count, cur.accr_start, settle, grid=sched.grid,
                                 freq=sched.freq, termination=ts.maturity_date) / cur.dcf
        frac = min(max(frac, Fraction(0)), Fraction(1))
        out = cur.outstanding
        scale = HUNDRED / out
        exps: List[Decimal] = []
        amts: List[Decimal] = []
        e = _dec(cur.n_regular * (1 - frac))
        for k in range(j, len(cfs)):
            if k > j:
                e += _dec(cfs[k].n_regular)
            exps.append(e)
            amts.append(cfs[k].total * scale)
        accrued = cur.interest * scale * _dec(frac)
        return Prepared(ts.bond_id, settle, ts.frequency, tuple(exps), tuple(amts),
                        tuple(c.pay_date for c in cfs[j:]), accrued, out, frac)


# ---- core valuation ------------------------------------------------------------------------
def dirty_from_yield(p: Prepared, y: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        base = ONE + y / p.freq
        if base <= 0:
            raise PricingError(f"yield {y} <= -frequency")
        ln = base.ln()
        return sum((a * (-e * ln).exp() for a, e in zip(p.amounts, p.exponents)), Decimal(0))


@dataclass(frozen=True)
class Valuation:
    bond_id: str
    settle: date
    yld: Decimal
    clean: Decimal           # % of outstanding
    dirty: Decimal
    accrued: Decimal
    macaulay: Decimal        # years
    modified: Decimal        # years
    convexity: Decimal
    dv01: Decimal            # price change per 100 outstanding for +1bp
    price_yield_elasticity: Decimal   # d ln(dirty) / d ln(y) = -ModDur * y


def risk(p: Prepared, y: Decimal) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
    """(macaulay, modified, convexity, dirty). Analytic, from the same discounted terms."""
    with localcontext() as ctx:
        ctx.prec = PREC
        f = Decimal(p.freq)
        base = ONE + y / f
        if base <= 0:
            raise PricingError("yield <= -frequency")
        ln = base.ln()
        pv_sum = Decimal(0)
        t_pv = Decimal(0)
        conv_pv = Decimal(0)
        for a, e in zip(p.amounts, p.exponents):
            pv = a * (-e * ln).exp()
            pv_sum += pv
            t_pv += pv * e / f
            conv_pv += pv * e * (e + ONE) / (f * f)
        mac = t_pv / pv_sum
        mod = mac / base
        conv = conv_pv / (base * base) / pv_sum
        return mac, mod, conv, pv_sum


def value_at_yield(ts: TermSheet, settle: date, y: Decimal, prepared: Optional[Prepared] = None) -> Valuation:
    p = prepared or prepare(ts, settle)
    with localcontext() as ctx:
        ctx.prec = PREC
        mac, mod, conv, dirty = risk(p, y)
        clean = dirty - p.accrued
        return Valuation(ts.bond_id, settle, y, clean, dirty, p.accrued, mac, mod, conv,
                         mod * dirty * BP, -mod * y)


def _solve_monotone_decreasing(fn: Callable[[Decimal], Decimal], dfn: Callable[[Decimal], Decimal],
                               target: Decimal, lo: Decimal, hi: Decimal, x0: Decimal,
                               tol: Decimal = Decimal("1e-22"), max_iter: int = 300) -> Decimal:
    """Safeguarded Newton on a strictly decreasing function: Newton step, bisection if it leaves the bracket."""
    flo, fhi = fn(lo) - target, fn(hi) - target
    if flo < 0 or fhi > 0:
        raise PricingError(f"target {target} outside solvable range [{fn(hi):.6f}, {fn(lo):.6f}]")
    x = min(max(x0, lo), hi)
    for _ in range(max_iter):
        v = fn(x) - target
        if v == 0:
            return x
        if v > 0:
            lo = x
        else:
            hi = x
        d = dfn(x)
        xn = x - v / d if d != 0 else (lo + hi) / 2
        if not (lo < xn < hi):
            xn = (lo + hi) / 2
        if abs(xn - x) < tol:
            return xn
        x = xn
    raise PricingError("solver did not converge")  # pragma: no cover


def _float_dirty(p: Prepared, y: float):
    f = float(p.freq)
    base = 1.0 + y / f
    ln = math.log(base)
    v = d = 0.0
    for a, e in zip(p._fa, p._fe):
        pv = a * math.exp(-e * ln)
        v += pv
        d += pv * e
    return v, -d / (f * base)


def _float_guess(p: Prepared, dirty: float) -> float:
    """Bracketed Newton in float64: gives ~1e-13 accuracy; Decimal then polishes to ~1e-30."""
    f = float(p.freq)
    lo, hi = -f * 0.99, 100.0
    y = 0.05
    for _ in range(200):
        try:
            v, d = _float_dirty(p, y)
        except OverflowError:
            lo = y
            y = 0.5 * (lo + hi)
            continue
        v -= dirty
        if v > 0:
            lo = y
        else:
            hi = y
        yn = y - v / d if d != 0 else 0.5 * (lo + hi)
        if not (lo < yn < hi):
            yn = 0.5 * (lo + hi)
        if abs(yn - y) < 1e-14:
            return yn
        y = yn
    return y


def yield_from_dirty(p: Prepared, dirty: Decimal, guess: Optional[Decimal] = None) -> Decimal:
    """Solve dirty(y) = target. Float bracketed Newton for a seed, then Decimal Newton polish; any failure
    falls back to the fully-Decimal safeguarded solver (slow but unconditionally bracketed)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        f = Decimal(p.freq)

        def fn(y):
            return dirty_from_yield(p, y)

        def dfn(y):
            base = ONE + y / f
            ln = base.ln()
            s = sum((a * e * (-e * ln).exp() for a, e in zip(p.amounts, p.exponents)), Decimal(0))
            return -s / (f * base)

        lo = -f * Decimal("0.999")
        hi = Decimal(100)
        if guess is None:
            fl_dirty = float(dirty)
            lo_f, hi_f = float(lo), 100.0
            try:
                out_of_range = _float_dirty(p, lo_f)[0] < fl_dirty or _float_dirty(p, hi_f)[0] > fl_dirty
            except OverflowError:
                out_of_range = False
            if not out_of_range:
                y = Decimal(_float_guess(p, fl_dirty))
                try:
                    for _ in range(10):
                        v = fn(y) - dirty
                        if v == 0:
                            return y
                        yn = y - v / dfn(y)
                        if not (lo < yn < hi):
                            break
                        if abs(yn - y) < Decimal("1e-24"):
                            return yn
                        y = yn
                except (PricingError, ArithmeticError):
                    pass
        return _solve_monotone_decreasing(fn, dfn, dirty, lo, hi, guess if guess is not None else Decimal("0.05"))


def yield_from_clean(ts: TermSheet, settle: date, clean: Decimal, prepared: Optional[Prepared] = None) -> Decimal:
    p = prepared or prepare(ts, settle)
    return yield_from_dirty(p, D_(clean) + p.accrued)


def D_(x) -> Decimal:
    if isinstance(x, float):
        raise ValidationError("float price refused; pass str/int/Decimal")
    return Decimal(x)


# ---- yield-to-worst (callable bonds) -------------------------------------------------------
def yield_to_worst(ts: TermSheet, settle: date, clean: Decimal) -> Tuple[Decimal, str]:
    """Minimum yield over {maturity} U {every future call date}. Returns (yield, scenario label)."""
    p = prepare(ts, settle)
    dirty = D_(clean) + p.accrued
    best = (yield_from_dirty(p, dirty), f"maturity {ts.maturity_date}")
    for d, px in ts.call_schedule:
        if ts.calendar.adjust(d, ts.bdc) <= settle:
            continue
        pc = prepare(ts, settle, terminate=(d, px))
        y = yield_from_dirty(pc, dirty)
        if y < best[0]:
            best = (y, f"call {d} @ {px}")
    return best


def price_to_worst(ts: TermSheet, settle: date, y: Decimal) -> Tuple[Decimal, str]:
    """Minimum clean price over maturity / call scenarios at yield y."""
    p = prepare(ts, settle)
    best = (dirty_from_yield(p, y) - p.accrued, "maturity")
    for d, px in ts.call_schedule:
        if ts.calendar.adjust(d, ts.bdc) <= settle:
            continue
        pc = prepare(ts, settle, terminate=(d, px))
        c = dirty_from_yield(pc, y) - pc.accrued
        if c < best[0]:
            best = (c, f"call {d} @ {px}")
    return best


# ---- money rounding at the settlement boundary --------------------------------------------
def settlement_amount(clean_pct: Decimal, accrued_pct: Decimal, nominal: Decimal, places: int = 2) -> Decimal:
    """Cash for a trade of ``nominal`` (current face): rounded half-up to minor units once, at the very end."""
    with localcontext() as ctx:
        ctx.prec = PREC
        raw = (clean_pct + accrued_pct) / HUNDRED * nominal
        return raw.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
