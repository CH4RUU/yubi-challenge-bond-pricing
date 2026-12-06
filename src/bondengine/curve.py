"""Zero curve (continuous compounding) with log-linear discount-factor interpolation; z-spread."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Sequence, Tuple

from .instrument import ValidationError
from .pricing import PREC, PricingError, Prepared, _solve_monotone_decreasing


@dataclass(frozen=True)
class ZeroCurve:
    """Nodes (t_years, zero_rate). r(t)*t is linear between nodes (=> log-linear DF); flat zero rate
    before the first node, flat *forward* after the last node."""
    tenors: Tuple[Decimal, ...]
    rates: Tuple[Decimal, ...]

    def __post_init__(self):
        probs = []
        if len(self.tenors) != len(self.rates) or not self.tenors:
            probs.append("curve needs >=1 node and equal-length tenors/rates")
        else:
            if any(t <= 0 for t in self.tenors):
                probs.append("tenors must be positive")
            if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
                probs.append("tenors must be strictly increasing")
            if any(r < Decimal("-0.05") or r > Decimal("1") for r in self.rates):
                probs.append("zero rates outside [-5%, 100%]")
        if probs:
            raise ValidationError(probs)

    def _rt(self, t: Decimal) -> Decimal:
        """Integrated rate r(t)*t."""
        ts, rs = self.tenors, self.rates
        if t <= 0:
            return Decimal(0)
        if t <= ts[0]:
            return rs[0] * t
        if t >= ts[-1]:
            if len(ts) == 1:
                return rs[0] * t
            fwd = (rs[-1] * ts[-1] - rs[-2] * ts[-2]) / (ts[-1] - ts[-2])
            return rs[-1] * ts[-1] + fwd * (t - ts[-1])
        for i in range(1, len(ts)):
            if t <= ts[i]:
                w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
                return rs[i - 1] * ts[i - 1] * (1 - w) + rs[i] * ts[i] * w
        raise AssertionError  # pragma: no cover

    def df(self, t: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = PREC
            return (-self._rt(t)).exp()


def curve_dirty(p: Prepared, curve: ZeroCurve, z: Decimal) -> Decimal:
    """PV of remaining cash flows (per 100 outstanding) with a continuous z-spread. Time = ACT/365F."""
    with localcontext() as ctx:
        ctx.prec = PREC
        tot = Decimal(0)
        for a, d in zip(p.amounts, p.pay_dates):
            t = Decimal((d - p.settle).days) / Decimal(365)
            tot += a * (-(curve._rt(t) + z * t)).exp()
        return tot


def z_spread(p: Prepared, curve: ZeroCurve, dirty: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC

        def fn(z):
            return curve_dirty(p, curve, z)

        def dfn(z):
            tot = Decimal(0)
            for a, d in zip(p.amounts, p.pay_dates):
                t = Decimal((d - p.settle).days) / Decimal(365)
                tot -= a * t * (-(curve._rt(t) + z * t)).exp()
            return tot

        return _solve_monotone_decreasing(fn, dfn, dirty, Decimal("-0.5"), Decimal("5"), Decimal("0.01"))
