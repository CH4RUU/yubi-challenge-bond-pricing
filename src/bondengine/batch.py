"""High-throughput float64 path (NumPy). Cash flows come from the exact engine, so schedules, stubs and
accrual are identical; only the discounting arithmetic is float. Parity vs the Decimal engine is a tested
invariant (see tests/test_batch_parity.py)."""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from .pricing import Compact, Prepared


class BatchPricer:
    """Many bonds, one settlement date each, priced/solved simultaneously with segment sums (np.bincount)."""

    def __init__(self, prepared: Sequence[Union[Prepared, Compact]]):
        self.n = len(prepared)
        lens = np.fromiter((p.n for p in prepared), dtype=np.int64, count=self.n)
        self.idx = np.repeat(np.arange(self.n), lens)
        self.e = np.fromiter((float(x) for p in prepared for x in p.exponents), dtype=np.float64)
        self.a = np.fromiter((float(x) for p in prepared for x in p.amounts), dtype=np.float64)
        self.f = np.fromiter((p.freq for p in prepared), dtype=np.float64, count=self.n)
        self.accrued = np.fromiter((float(p.accrued) for p in prepared), dtype=np.float64, count=self.n)
        self.f_cf = self.f[self.idx]

    def _terms(self, y: np.ndarray):
        base = 1.0 + y / self.f
        if np.any(base <= 0):
            raise ValueError("yield <= -frequency")
        return base, np.log(base)

    def dirty(self, y: np.ndarray) -> np.ndarray:
        _, ln = self._terms(y)
        pv = self.a * np.exp(-self.e * ln[self.idx])
        return np.bincount(self.idx, weights=pv, minlength=self.n)

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def risk(self, y: np.ndarray):
        """(dirty, macaulay, modified, convexity) per bond."""
        base, ln = self._terms(y)
        pv = self.a * np.exp(-self.e * ln[self.idx])
        s0 = np.bincount(self.idx, weights=pv, minlength=self.n)
        s1 = np.bincount(self.idx, weights=pv * self.e / self.f_cf, minlength=self.n)
        s2 = np.bincount(self.idx, weights=pv * self.e * (self.e + 1) / (self.f_cf ** 2), minlength=self.n)
        mac = s1 / s0
        return s0, mac, mac / base, s2 / (base ** 2) / s0

    def solve_yield(self, clean: np.ndarray, tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
        """Vectorised safeguarded Newton (bracketed). Raises if any price is outside the solvable range."""
        with np.errstate(over="ignore", invalid="ignore"):
            return self._solve_yield(clean, tol, max_iter)

    def _solve_yield(self, clean, tol, max_iter):
        target = np.asarray(clean, dtype=np.float64) + self.accrued
        lo = -self.f * 0.9
        hi = np.full(self.n, 100.0)
        if np.any(self.dirty(lo) < target) or np.any(self.dirty(hi) > target):
            bad = np.nonzero((self.dirty(lo) < target) | (self.dirty(hi) > target))[0]
            raise ValueError(f"{len(bad)} prices outside solvable range, first index {bad[0]}")
        y = np.clip(np.full(self.n, 0.05), lo, hi)
        for _ in range(max_iter):
            base, ln = self._terms(y)
            pv = self.a * np.exp(-self.e * ln[self.idx])
            v = np.bincount(self.idx, weights=pv, minlength=self.n) - target
            d = -np.bincount(self.idx, weights=pv * self.e, minlength=self.n) / (self.f * base)
            lo = np.where(v > 0, y, lo)
            hi = np.where(v <= 0, y, hi)
            yn = y - v / d
            bad = ~((yn > lo) & (yn < hi)) | ~np.isfinite(yn)
            yn = np.where(bad, 0.5 * (lo + hi), yn)
            if np.max(np.abs(yn - y)) < tol:
                return yn
            y = yn
        return y
