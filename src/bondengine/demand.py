"""Price elasticity of demand for a bond issue (primary book-building) and its link to yield risk.

Demand curve Q(P) = total order size with limit price >= P (a non-increasing step function).
We provide (i) empirical arc elasticity, (ii) a constant-elasticity fit  ln Q = a - eta ln P  with a standard
error / 95% CI, (iii) the clearing price for an offering size and the revenue-maximising price, and
(iv) the chain-rule conversion to elasticity w.r.t. YIELD using the bond's modified duration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Order:
    investor: str
    limit_price: Decimal     # clean price, % of par: max price the investor will pay
    quantity: Decimal        # face amount


class OrderBook:
    def __init__(self, orders: Sequence[Order]):
        good = [o for o in orders if o.quantity > 0 and o.limit_price > 0]
        if not good:
            raise ValueError("order book has no valid orders")
        self.orders = tuple(sorted(good, key=lambda o: -o.limit_price))
        self._prices = [o.limit_price for o in self.orders]           # descending
        cum, tot = [], Decimal(0)
        for o in self.orders:
            tot += o.quantity
            cum.append(tot)
        self._cum = cum
        self._lim = np.array([float(o.limit_price) for o in self.orders])       # descending
        self._qty = np.array([float(o.quantity) for o in self.orders])

    @property
    def total(self) -> Decimal:
        return self._cum[-1]

    def demand(self, price: Decimal) -> Decimal:
        """Q(P): quantity demanded at price P (orders with limit >= P)."""
        q = Decimal(0)
        for p, c in zip(self._prices, self._cum):
            if p >= price:
                q = c
            else:
                break
        return q

    def candidate_prices(self) -> List[Decimal]:
        return sorted(set(self._prices))

    # -- elasticity ---------------------------------------------------------------------------
    def arc_elasticity(self, p1: Decimal, p2: Decimal) -> float:
        """Midpoint (arc) elasticity between two prices. Negative for a downward-sloping demand curve."""
        q1, q2 = float(self.demand(p1)), float(self.demand(p2))
        if q1 <= 0 or q2 <= 0 or p1 == p2:
            raise ValueError("arc elasticity needs two distinct prices with positive demand")
        a, b = float(p1), float(p2)
        return ((q2 - q1) / ((q1 + q2) / 2)) / ((b - a) / ((a + b) / 2))

    def fit_constant_elasticity(self, grid: Optional[Sequence[Decimal]] = None):
        """OLS of ln Q on ln P on a price grid. Returns dict(eta, se, ci95, r2, n). eta>0 means Q ~ P^-eta."""
        pts = list(grid) if grid is not None else self.candidate_prices()
        xs, ys = [], []
        for p in pts:
            q = self.demand(p)
            if q > 0:
                xs.append(math.log(float(p)))
                ys.append(math.log(float(q)))
        n = len(xs)
        if n < 3:
            raise ValueError("need >=3 price points with positive demand")
        x, y = np.array(xs), np.array(ys)
        xm, ym = x.mean(), y.mean()
        sxx = float(((x - xm) ** 2).sum())
        if sxx == 0:
            raise ValueError("degenerate price grid")
        slope = float(((x - xm) * (y - ym)).sum() / sxx)
        icpt = ym - slope * xm
        resid = y - (icpt + slope * x)
        sse = float((resid ** 2).sum())
        sst = float(((y - ym) ** 2).sum())
        se = math.sqrt(sse / (n - 2) / sxx) if n > 2 else float("nan")
        tcrit = _t95(n - 2)
        return {"eta": -slope, "se": se, "ci95": (-slope - tcrit * se, -slope + tcrit * se),
                "r2": 1 - sse / sst if sst > 0 else 1.0, "n": n}

    @staticmethod
    def _ols_eta(lim: np.ndarray, qty: np.ndarray, grid: np.ndarray) -> float:
        """eta from OLS of ln Q(P) on ln P over ``grid`` (orders given as arrays; any order)."""
        idx = np.argsort(-lim)
        cum = np.cumsum(qty[idx])
        neg = -lim[idx]                                   # ascending
        k = np.searchsorted(neg, -grid, side="right")     # number of orders with limit >= grid price
        ok = k > 0
        if ok.sum() < 3:
            return float("nan")
        x, y = np.log(grid[ok]), np.log(cum[k[ok] - 1])
        xm = x - x.mean()
        return float(-(xm * (y - y.mean())).sum() / (xm ** 2).sum())

    def bootstrap_elasticity(self, grid: Sequence[Decimal], n_boot: int = 400, seed: int = 0):
        """Percentile-bootstrap (resampling ORDERS) CI for eta. Robust to the strong autocorrelation that
        makes the naive OLS interval on a cumulative curve far too narrow."""
        g = np.array([float(p) for p in grid])
        rng = np.random.default_rng(seed)
        n = len(self._lim)
        etas = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, n)
            e = self._ols_eta(self._lim[ix], self._qty[ix], g)
            if not math.isnan(e):
                etas.append(e)
        a = np.array(etas)
        return {"eta": self._ols_eta(self._lim, self._qty, g), "ci95": (float(np.percentile(a, 2.5)),
                float(np.percentile(a, 97.5))), "n_boot": len(a)}

    # -- decisions ----------------------------------------------------------------------------
    def clearing_price(self, size: Decimal) -> Optional[Decimal]:
        """Highest price at which cumulative demand covers the offering. None if book is under-covered."""
        for p, c in zip(self._prices, self._cum):
            if c >= size:
                return p
        return None

    def revenue_maximising_price(self, size: Decimal) -> Tuple[Decimal, Decimal]:
        """argmax over limit prices of P * min(Q(P), size) / 100. Returns (price, proceeds)."""
        best = (Decimal(0), Decimal(-1))
        for p in self.candidate_prices():
            rev = p * min(self.demand(p), size) / Decimal(100)
            if rev > best[1] or (rev == best[1] and p > best[0]):
                best = (p, rev)
        return best


def _t95(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
             10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000}
    if df in table:
        return table[df]
    keys = sorted(table)
    for a, b in zip(keys, keys[1:]):
        if a < df < b:
            return table[a] + (table[b] - table[a]) * (df - a) / (b - a)
    return 1.96 if df > 60 else table[1]


def elasticity_wrt_yield(eta_price: float, modified_duration: float, yld: float, clean: float, dirty: float) -> float:
    """Chain rule: eps_{Q,y} = eps_{Q,P} * eps_{P,y}, with eps_{P,y} = -ModDur * y * (dirty/clean).

    eps_{Q,P} = -eta_price. Positive result: higher yield (cheaper bond) raises demand.
    """
    eps_py = -modified_duration * yld * dirty / clean
    return (-eta_price) * eps_py
