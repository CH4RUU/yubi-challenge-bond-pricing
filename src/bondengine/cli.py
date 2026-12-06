"""End-to-end driver: load data -> validate market data -> price -> risk -> elasticity -> self-checks -> benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
from typing import Dict, List

import numpy as np

from . import __version__
from .batch import BatchPricer
from .curve import curve_dirty, z_spread
from .dates import Calendar
from .demand import Order, OrderBook, elasticity_wrt_yield
from .instrument import TermSheet, ValidationError
from .marketdata import load_curve, load_quotes, read_csv
from .pricing import (Prepared, PricingError, dirty_from_yield, prepare, price_to_worst, risk, value_at_yield,
                      yield_from_dirty, yield_to_worst)
from .sample import random_term_sheets, synthetic_order_book


def load_term_sheets(path: str):
    with open(path) as fh:
        doc = json.load(fh)
    cals = {k: Calendar.of(k, [date.fromisoformat(d) for d in v]) for k, v in doc.get("calendars", {}).items()}
    sheets = [TermSheet.from_dict(b, cals) for b in doc["bonds"]]
    return date.fromisoformat(doc["valuation_date"]), sheets


def _prep(args):
    ts, val = args
    return prepare(ts, ts.settlement_date(val))


def _prep_compact(args):
    return _prep(args).compact()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def section(title):
    print(f"\n=== {title} " + "=" * max(0, 74 - len(title)))


def run(args) -> int:
    t_start = time.perf_counter()
    data = args.data
    valuation, sheets = load_term_sheets(os.path.join(data, "term_sheets.json"))
    report: Dict = {"engine_version": __version__, "valuation_date": valuation.isoformat()}

    # 1. market data -----------------------------------------------------------------------
    section("1. Market data validation")
    curve = load_curve(read_csv(os.path.join(data, "curve.csv")))
    ql = load_quotes(read_csv(os.path.join(data, "quotes.csv")), valuation)
    print(f"curve nodes: {len(curve.tenors)} | quotes accepted: {len(ql.accepted)} | rejected: {len(ql.rejected)}")
    for line, bid, why in ql.rejected:
        print(f"  quarantined line {line} [{bid or '<blank>'}]: {why}")
    report["quotes_rejected"] = [{"line": l, "bond_id": b, "reason": w} for l, b, w in ql.rejected]

    # 2. pricing ---------------------------------------------------------------------------
    section("2. Exact (Decimal) pricing from market quotes")
    hdr = f"{'bond':<15}{'settle':<12}{'mid':>9}{'AI':>9}{'YTM %':>9}{'ModDur':>8}{'Conv':>9}{'DV01':>9}{'z-sprd bp':>10}  notes"
    print(hdr)
    rows = []
    for ts in sheets:
        q = ql.accepted.get(ts.bond_id)
        if q is None:
            print(f"{ts.bond_id:<15}-- no valid quote, skipped")
            continue
        settle = ts.settlement_date(valuation)
        p = prepare(ts, settle)
        clean = q.mid
        y = yield_from_dirty(p, clean + p.accrued)
        v = value_at_yield(ts, settle, y, p)
        z = z_spread(p, curve, clean + p.accrued)
        note = []
        if ts.call_schedule:
            ytw, scen = yield_to_worst(ts, settle, clean)
            note.append(f"YTW {ytw * 100:.4f}% ({scen})")
        assert abs(v.clean - clean) < Decimal("1e-15"), "price<->yield round trip violated"
        rows.append({"bond_id": ts.bond_id, "settle": settle.isoformat(), "clean": str(clean), "accrued": str(p.accrued),
                     "ytm": str(y), "mod_duration": str(v.modified), "convexity": str(v.convexity),
                     "dv01": str(v.dv01), "z_spread_bp": str(z * 10000),
                     "ytw": str(ytw) if ts.call_schedule else None})
        print(f"{ts.bond_id:<15}{settle.isoformat():<12}{clean:>9.4f}{p.accrued:>9.4f}{y * 100:>9.4f}"
              f"{v.modified:>8.3f}{v.convexity:>9.2f}{v.dv01:>9.5f}{z * 10000:>10.1f}  {' '.join(note)}")
    report["valuations"] = rows

    # 3. elasticity ------------------------------------------------------------------------
    section("3. Price elasticity of demand (primary book-building)")
    book = OrderBook([Order(r["investor"], Decimal(r["limit_price"]), Decimal(r["quantity"]))
                      for r in read_csv(os.path.join(data, "order_book.csv"))])
    issue_ts = next(t for t in sheets if t.bond_id == "GSEC-2036")
    settle = issue_ts.settlement_date(valuation)
    size = Decimal(12000)
    grid = [Decimal(x) for x in range(90, 111)]
    fit = book.fit_constant_elasticity(grid)
    boot = book.bootstrap_elasticity(grid, n_boot=400, seed=args.seed)
    clear = book.clearing_price(size)
    rev_p, rev = book.revenue_maximising_price(size)
    print(f"orders: {len(book.orders)} | total demand {book.total} | offering size {size}")
    print(f"constant-elasticity fit  eta = {fit['eta']:.3f}  (bootstrap 95% CI {boot['ci95'][0]:.3f}..{boot['ci95'][1]:.3f}, "
          f"R2 {fit['r2']:.3f}; naive OLS CI {fit['ci95'][0]:.3f}..{fit['ci95'][1]:.3f} is too narrow)")
    print(f"clearing price (covers size) = {clear} | revenue-maximising price = {rev_p} (proceeds {rev:.1f})")
    el = {"fit": {k: (list(v) if isinstance(v, tuple) else v) for k, v in fit.items()},
          "bootstrap_ci95": list(boot["ci95"]),
          "clearing_price": str(clear), "revenue_max_price": str(rev_p)}
    if clear is not None:
        arc = book.arc_elasticity(clear - 1, clear + 1)
        p = prepare(issue_ts, settle)
        y = yield_from_dirty(p, clear + p.accrued)
        v = value_at_yield(issue_ts, settle, y, p)
        eyy = elasticity_wrt_yield(fit["eta"], float(v.modified), float(y), float(clear), float(v.dirty))
        print(f"arc elasticity around clearing price = {arc:.3f} | clearing yield = {y * 100:.4f}% | "
              f"demand elasticity wrt YIELD = {eyy:+.3f}")
        el.update(arc_elasticity=arc, clearing_yield=str(y), elasticity_wrt_yield=eyy)
    report["elasticity"] = el

    # 4. invariants on an out-of-sample universe -----------------------------------------
    section(f"4. Invariant self-check on {args.selfcheck} random out-of-sample bonds (seed {args.seed})")
    uni = random_term_sheets(args.selfcheck, args.seed, valuation)
    worst_rt = Decimal(0)
    n_ok = 0
    for ts in uni:
        p = _prep((ts, valuation))
        y0 = Decimal("0.0725")
        d = dirty_from_yield(p, y0)
        y1 = yield_from_dirty(p, d)
        worst_rt = max(worst_rt, abs(y1 - y0))
        n_ok += 1
    batch = BatchPricer([_prep((t, valuation)) for t in uni])
    yb = np.full(len(uni), 0.0725)
    fl = batch.dirty(yb)
    ex = [float(dirty_from_yield(_prep((t, valuation)), Decimal("0.0725"))) for t in uni]
    parity = float(np.max(np.abs(fl - np.array(ex))))
    print(f"yield->price->yield round-trip max |dy| = {worst_rt:.2E} over {n_ok} bonds")
    print(f"float64 batch vs exact Decimal: max |price diff| = {parity:.2E}")
    assert parity < 1e-8 and worst_rt < Decimal("1e-18")
    report["invariants"] = {"roundtrip_max_dy": str(worst_rt), "float_parity_max_abs": parity, "n": n_ok}

    # 5. benchmark -------------------------------------------------------------------------
    section(f"5. Benchmark ({args.bench} random bonds)")
    bench = random_term_sheets(args.bench, args.seed + 1, valuation)
    fresh = [replace(t) for t in bench]                  # no memoised schedules: cold path is measured honestly
    t0 = time.perf_counter()
    prepared: List[Prepared] = [_prep((t, valuation)) for t in fresh]
    t_ser = time.perf_counter() - t0
    fresh = [replace(t) for t in bench]
    workers = max(1, min(os.cpu_count() or 1, 8))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex_:
        par = list(ex_.map(_prep_compact, [(t, valuation) for t in fresh], chunksize=64))
    t_par = time.perf_counter() - t0
    assert par == [p.compact() for p in prepared], "parallel result differs from serial"
    print(f"cold path (term sheet -> cash flows -> resolved): serial {t_ser:.2f}s = {args.bench / t_ser:,.0f} bonds/s; "
          f"{workers} procs {t_par:.2f}s = {args.bench / t_par:,.0f} bonds/s; results bit-identical")

    lat = []
    y = Decimal("0.07")
    for p in prepared[:500]:
        a = time.perf_counter_ns()
        dirty_from_yield(p, y)
        lat.append((time.perf_counter_ns() - a) / 1e3)
    lat_s = []
    for p in prepared[:200]:
        d = dirty_from_yield(p, Decimal("0.0612"))
        a = time.perf_counter_ns()
        yield_from_dirty(p, d)
        lat_s.append((time.perf_counter_ns() - a) / 1e3)
    print(f"exact Decimal price(y): p50 {pct(lat, .5):.0f}us p99 {pct(lat, .99):.0f}us | "
          f"exact yield solve: p50 {pct(lat_s, .5):.0f}us p99 {pct(lat_s, .99):.0f}us")

    bp = BatchPricer(prepared)
    n_cf = len(bp.a)
    scen = np.linspace(0.02, 0.15, args.scenarios)
    t0 = time.perf_counter()
    for s in scen:
        bp.dirty(np.full(bp.n, s))
    t_price = time.perf_counter() - t0
    n_prices = bp.n * len(scen)
    prices = bp.clean(np.full(bp.n, 0.0713))
    t0 = time.perf_counter()
    for _ in range(5):
        ysol = bp.solve_yield(prices)
    t_solve = (time.perf_counter() - t0) / 5
    print(f"float64 batch: {n_cf:,} cash flows; {n_prices:,} prices in {t_price:.2f}s = {n_prices / t_price:,.0f} prices/s; "
          f"yield solve for {bp.n:,} bonds in {t_solve * 1e3:.0f}ms = {bp.n / t_solve:,.0f} solves/s")
    print(f"batch yield-solve max |y - 0.0713| = {np.max(np.abs(ysol - 0.0713)):.2E}")
    report["benchmark"] = {
        "n_bonds": args.bench, "workers": workers, "cold_serial_bonds_per_s": args.bench / t_ser,
        "cold_parallel_bonds_per_s": args.bench / t_par,
        "exact_price_us_p50": pct(lat, .5), "exact_price_us_p99": pct(lat, .99),
        "exact_solve_us_p50": pct(lat_s, .5), "exact_solve_us_p99": pct(lat_s, .99),
        "batch_cashflows": n_cf, "batch_prices_per_s": n_prices / t_price, "batch_solves_per_s": bp.n / t_solve,
        "python": sys.version.split()[0], "numpy": np.__version__, "cpus": os.cpu_count()}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"\nwrote {os.path.join(args.out, 'report.json')} | total wall time {time.perf_counter() - t_start:.1f}s")
    return 0


def gen_data(args) -> int:
    book = synthetic_order_book(args.seed)
    path = os.path.join(args.data, "order_book.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["investor", "limit_price", "quantity"])
        for o in book.orders:
            w.writerow([o.investor, o.limit_price, o.quantity])
    print(f"wrote {path} ({len(book.orders)} orders)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="end-to-end demo + invariants + benchmark")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="out")
    r.add_argument("--seed", type=int, default=20261204)
    r.add_argument("--selfcheck", type=int, default=500)
    r.add_argument("--bench", type=int, default=10000)
    r.add_argument("--scenarios", type=int, default=100)
    g = sub.add_parser("gen-data", help="regenerate the synthetic order book")
    g.add_argument("--data", default="data/sample")
    g.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    if a.cmd == "gen-data":
        return gen_data(a)
    if a.cmd in (None, "run"):
        if a.cmd is None:
            a = r.parse_args([])
        return run(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
