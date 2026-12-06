"""Market-data ingestion with validation and quarantine: bad rows never crash or silently corrupt pricing."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, List, Optional, Tuple

from .curve import ZeroCurve
from .instrument import ValidationError


@dataclass(frozen=True)
class Quote:
    bond_id: str
    bid: Optional[Decimal]
    ask: Optional[Decimal]
    as_of: date

    @property
    def mid(self) -> Decimal:
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        v = self.bid if self.bid is not None else self.ask
        assert v is not None
        return v


@dataclass
class QuoteLoad:
    accepted: Dict[str, Quote] = field(default_factory=dict)
    rejected: List[Tuple[int, str, str]] = field(default_factory=list)   # (line, bond_id, reason)


def _num(s: str) -> Optional[Decimal]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        raise ValueError(f"not a number: {s!r}")
    if not d.is_finite():
        raise ValueError(f"non-finite: {s!r}")
    return d


def load_quotes(rows: Iterable[dict], valuation_date: date, max_age_days: int = 5,
                price_bounds=(Decimal("1"), Decimal("300"))) -> QuoteLoad:
    """Accept only sane quotes: finite, positive, in bounds, not crossed, not stale, not duplicated-conflicting."""
    out = QuoteLoad()
    for line, r in enumerate(rows, start=2):
        bid_id = (r.get("bond_id") or "").strip()
        try:
            if not bid_id:
                raise ValueError("missing bond_id")
            bid, ask = _num(r.get("bid", "")), _num(r.get("ask", ""))
            if bid is None and ask is None:
                raise ValueError("no bid and no ask")
            for v in (bid, ask):
                if v is not None and not price_bounds[0] <= v <= price_bounds[1]:
                    raise ValueError(f"price {v} outside bounds {price_bounds}")
            if bid is not None and ask is not None and bid > ask:
                raise ValueError(f"crossed market bid {bid} > ask {ask}")
            as_of = date.fromisoformat((r.get("as_of") or "").strip())
            if as_of > valuation_date:
                raise ValueError(f"quote dated in the future {as_of}")
            if valuation_date - as_of > timedelta(days=max_age_days):
                raise ValueError(f"stale quote ({(valuation_date - as_of).days}d old)")
            if bid_id in out.accepted:
                raise ValueError("duplicate quote for bond")
            out.accepted[bid_id] = Quote(bid_id, bid, ask, as_of)
        except ValueError as e:
            out.rejected.append((line, bid_id, str(e)))
    return out


def read_csv(path: str) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_curve(rows: Iterable[dict]) -> ZeroCurve:
    pts = []
    for r in rows:
        try:
            pts.append((Decimal(r["tenor_years"]), Decimal(r["zero_rate"])))
        except (InvalidOperation, KeyError) as e:
            raise ValidationError(f"bad curve row {r}: {e}")
    pts.sort()
    return ZeroCurve(tuple(t for t, _ in pts), tuple(r for _, r in pts))
