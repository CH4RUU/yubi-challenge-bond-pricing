# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, convention-complete bond pricing engine with two numerical paths that are proven equivalent:

* **Exact path** – 40-digit `Decimal` arithmetic, exact `Fraction` day-count fractions. The reference / "source of truth".
* **Fast path** – float64 NumPy segment-sum kernels (≈1.2 M prices/s, ≈25 k yield solves/s) fed by the *same* cash flows.

Plus market-data ingestion with quarantine, zero-curve / z-spread valuation, callable-bond yield-to-worst, and a
**price-elasticity-of-demand** module for primary book-building (demand curve → elasticity → clearing price → yield).

## Run (one command)

```bash
make run          # docker build (pinned) + run end-to-end on data/sample  (~40 s)
make docker-test  # same image, runs the full pytest suite (333 tests)
make local        # no Docker: venv from pinned requirements + run
```

Raw equivalent: `docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine`.
Outputs are printed and written to `out/report.json` inside the container.
Options: `python -m bondengine run --bench 20000 --selfcheck 1000 --seed 1`.

## Execution flow

```
data/sample/term_sheets.json ─┐                                   ┌─► exact price / accrued / YTM / YTW
data/sample/quotes.csv ───────┼─► validate & quarantine ─► prepare ├─► Macaulay, modified, convexity, DV01
data/sample/curve.csv ────────┘   (marketdata.py)       (schedule │─► z-spread vs zero curve
                                                       → cashflows│─► float64 BatchPricer (parity-checked)
data/sample/order_book.csv ─► demand.py ─► elasticity, clearing price, revenue-max price, d(Q)/d(yield)
```

| module | responsibility |
|---|---|
| `dates.py` | month arithmetic with EOM rule (anchor-based, no drift), business-day conventions, holiday calendars |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, 30/360 Bond, 30U/360, 30E/360, 30E/360 ISDA (exact `Fraction`) |
| `schedule.py` | coupon schedule: short/long front & back stubs, EOM, adjusted payment dates, notional ICMA grid |
| `instrument.py` | `TermSheet` (validation, step-ups, amortisation, call schedule), cash-flow construction |
| `pricing.py` | street/ICMA price↔yield, accrued, duration/convexity/DV01, YTW/PTW, settlement rounding |
| `curve.py` | zero curve (log-linear DF), curve PV, z-spread |
| `marketdata.py` | quote/curve loading, rejects crossed/stale/NaN/future/duplicate rows without crashing |
| `batch.py` | vectorised pricer/risk/yield-solver |
| `demand.py` | order book, elasticity (arc, constant-elasticity fit, bootstrap CI), clearing & revenue-max price |
| `sample.py` | seeded random term-sheet universes (out-of-sample/stress) and synthetic order books |

## Conventions (what "correct" means here)

* Yield = nominal annual, compounded `frequency`× (street convention). Discount exponent for the first flow is
  `n·(1 − accrued_fraction)` in *regular-period* units, so stubs and long/short first periods price consistently;
  for ordinary periods this is exactly Excel `PRICE` / ISMA `DSC/E`.
* Regular periods of 30/360-family and ICMA bonds pay exactly `rate/frequency`; other bases use the actual fraction.
* Prices are % of **outstanding** principal (amortising bonds); accrual uses unadjusted dates, payment uses adjusted dates.
  Settlement between accrual end and a holiday-delayed payment date accrues the full coupon and still receives it.
* Money is rounded **once**, half-up, at the settlement boundary (`settlement_amount`); everything upstream is unrounded.
* Floats are refused at the input boundary (`ValidationError`) so binary noise cannot enter the reference engine.

## Tests

`pytest` (config in `pytest.ini`): 333 tests — Excel/ISDA published oracles, closed-form identities, Hypothesis
property tests (schedule invariants, day-count additivity, price monotonicity, round-trips), 250-bond random universe,
float-vs-Decimal parity, thread/process determinism, adversarial inputs, market-data fuzz, CLI end-to-end.
