"""Deterministic generators: random term-sheet universes (stress / out-of-sample) and synthetic order books."""
from __future__ import annotations

import random
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from typing import List

from .dates import BDC, Calendar
from .daycount import DayCount
from .demand import Order, OrderBook
from .instrument import TermSheet
from .schedule import StubRule

SAMPLE_HOLIDAYS = frozenset(date(y, m, d) for y in range(2024, 2060) for m, d in
                            [(1, 26), (8, 15), (10, 2), (12, 25)])
IN_SAMPLE = Calendar.of("IN-SAMPLE", SAMPLE_HOLIDAYS)


def random_term_sheets(n: int, seed: int, valuation: date) -> List[TermSheet]:
    """Random but *valid* term sheets spanning every convention the engine supports."""
    rng = random.Random(seed)
    out: List[TermSheet] = []
    for i in range(n):
        freq = rng.choice([1, 2, 2, 2, 4, 12])
        life_days = rng.randint(40, 365 * 25)
        maturity = valuation + timedelta(days=life_days)
        issue = valuation - timedelta(days=rng.randint(1, 365 * 6))
        if rng.random() < 0.1:                                   # when-issued style: issue after valuation
            issue = valuation + timedelta(days=rng.randint(1, 20))
            if issue >= maturity:
                issue = valuation
        coupon = Decimal(rng.randint(0, 1200)) / Decimal(10000)
        ts = TermSheet(
            bond_id=f"R{seed}-{i:06d}", issue_date=issue, maturity_date=maturity, coupon_rate=coupon,
            frequency=freq, day_count=rng.choice(list(DayCount)), bdc=rng.choice(list(BDC)),
            calendar=rng.choice([Calendar(), IN_SAMPLE]), eom=rng.random() < 0.3,
            stub=rng.choice(list(StubRule)), settlement_lag=rng.choice([0, 1, 2]),
            redemption_pct=rng.choice([Decimal(100)] * 4 + [Decimal(105)]))
        periods = ts.schedule.periods
        extra = {}
        if len(periods) > 4 and rng.random() < 0.15:             # step-up
            c = periods[len(periods) // 2].accr_start
            extra["coupon_steps"] = ((c, coupon + Decimal("0.01")),)
        if len(periods) > 6 and rng.random() < 0.15:             # amortizing
            ds = [p.accr_end for p in periods[:-1]]
            pick = sorted(rng.sample(ds, 2))
            extra["amortization"] = tuple((d, Decimal(20)) for d in pick)
        if len(periods) > 6 and rng.random() < 0.15:             # callable
            ds = [p.accr_end for p in periods[:-1]]
            extra["call_schedule"] = tuple((d, Decimal(102)) for d in sorted(rng.sample(ds, 2)))
        out.append(replace(ts, **extra) if extra else ts)
    return out


def synthetic_order_book(seed: int, n_orders: int = 400, true_eta: float = 6.0, p_min: float = 85.0,
                         total_size: float = 20000.0) -> OrderBook:
    """Limit prices ~ Pareto(p_min, eta): P(limit >= p) = (p/p_min)^-eta, so Q(P) ~ P^-eta above p_min.
    Quantities are i.i.d. (mean total_size/n_orders), so the *true* elasticity of demand is -true_eta."""
    rng = random.Random(seed)
    orders = []
    for i in range(n_orders):
        u = 1.0 - rng.random()                       # (0, 1]
        lim = min(p_min * u ** (-1.0 / true_eta), 140.0)
        qty = total_size / n_orders * (0.5 + rng.random())
        orders.append(Order(f"INV{i:03d}", Decimal(f"{lim:.3f}"), Decimal(f"{qty:.0f}")))
    return OrderBook(orders)
