# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** CHARU JAGGUKA
**Institution & Roll Identifier:** VIT BHOPAL UNIVERSITY | 23BCE11698
**GitHub Repository Link:** https://github.com/CH4RUU/yubi-challenge-bond-pricing
**Target Commit Hash:** f6085af852a7701895d7ff5782956461024360d3 (code freeze; the submitted SHA is the later commit that only fills in this header)

## 1. Problem Definition
Price bonds *deterministically* from market data and term-sheet conventions (day counts, stubs, EOM, business-day rules, step-ups, amortisation, calls), compute risk, and model how **demand responds to price** (elasticity) so an issuer can set a price/yield. Same inputs ⇒ bit-identical outputs; float noise never reaches the reference answer.

## 2. Solution Approach with use case
**User flow:** (1) load term sheets, quotes, zero curve, order book → (2) bad market data is quarantined with reasons → (3) each bond is priced from its quote: clean/dirty/accrued, YTM, YTW, z-spread, risk → (4) the desk reads elasticity, clearing price, revenue-maximising price and elasticity w.r.t. *yield* → (5) the same cash flows reprice at millions of yield scenarios in a float64 kernel.
**Trade-offs:** exact Decimal path for audit/settlement, float64 for throughput, parity tested. Prices per 100 of *outstanding* (amortisers). Street compounding (matches Excel/ISMA) in every period, including the last, instead of money-market simple interest.

## 3. User Interface Design
CLI report (`python -m bondengine run`) plus `out/report.json`; no GUI.

## 4. System Architecture & Technical Approach
Dirty price: `P = Σ CFᵢ·(1+y/f)^(−eᵢ)`, `e₀ = n₀(1−frac)`, `eᵢ = eᵢ₋₁ + nᵢ`, where *n* = period length in regular periods (stubs: short <1, long >1) and *frac* = accrued fraction under the bond's day count. Accrued = coupon·frac; clean = dirty − accrued. Macaulay `Σ(eᵢ/f)PVᵢ/P`, modified `/(1+y/f)`, convexity `Σ PVᵢ eᵢ(eᵢ+1)/f² /(1+y/f)² /P`.
**Data structures:** frozen dataclasses (thread-safe); `Fraction` day counts; 40-digit `Decimal` money; ACT/ACT ICMA via a notional regular grid, so stubs and mid-period settlement share one overlap formula.
**Yield solve:** price is strictly decreasing and convex in *y* ⇒ bracketed Newton converges; float seed + Decimal polish (≈4× faster), bisection-safeguarded Decimal fallback.
**Batch kernel:** cash flows flattened to arrays, `np.bincount` segment sums (deterministic order), vectorised bracketed Newton.
**Elasticity:** `Q(P)` = orders with limit ≥ P. Arc elasticity; fit `ln Q = a − η ln P` with **bootstrap** CI; clearing price (highest P covering size); revenue-max `argmax P·min(Q,size)`; chain rule `ε_{Q,y} = −η·(−D_mod·y·dirty/clean)`.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (all tested):** par price at a coupon date when y = coupon (error <1e-30); zero-coupon closed form; price strictly decreasing in y; y→P→y round trip <1e-20 (observed 1e-38); analytic duration/convexity = finite-difference; Σprincipal = face; float64 path = Decimal path (rel. err <1e-11); schedules contiguous, strictly increasing, ≤1 stub, pay dates are business days; demand non-increasing; parallel/threaded results bit-identical to serial.
**Oracles:** published Excel `PRICE`/`YIELD`/`DURATION`/`MDURATION` examples, ISDA ACT/ACT example, closed-form annuity.
**Adversarial:** float inputs refused; NaN/Inf/crossed/stale/future/duplicate quotes; malformed term sheets; settlement on/after maturity; unsolvable prices (`PricingError`); negative yields; leap-day/EOM; holiday-delayed coupons; all-holiday calendar; off-schedule call dates.

## 6. Empirical Benchmarks & Performance Metrics
*Env:* Apple-silicon Mac (8 logical CPUs, 4 performance), Python 3.12.6, NumPy 2.5.5, 10,000 seeded random bonds (all conventions, 1–25 y, 491k cash flows), seed 20261204.
| metric | result |
|---|---|
| cold path term sheet→resolved cash flows | 1.7 k bonds/s serial; 3.5–6.3 k/s on 8 procs (load-dependent) |
| exact price(y), p50 / p99 | 0.65 ms / 6.7 ms |
| exact yield solve, p50 / p99 | 2.6 ms / 27 ms |
| float64 batch repricing | 1.2 M prices/s |
| float64 batch yield solve | 25.7 k bonds/s, max err 9e-14 |
| float vs Decimal | max abs price diff 1e-12 |
| order-book fit (true η = 6) | η̂ = 5.75, bootstrap 95% CI 4.8–6.9 |
End-to-end `make run`: ≈25–40 s. Baseline = the exact Decimal engine (accuracy) and serial execution (speed).

## 7. Trade-Off Analysis & Scalability Limits
The exact path is ~65× (solve) to ~800× (price) slower than float64; kept for audit and settlement. **At 10× scale** the bottleneck is Python object creation (Fractions/Decimals) in schedule/cash-flow construction, not discounting. Remedies: cache schedules by (issue, maturity, freq, stub, EOM, calendar); integer-day arithmetic; compile the cold path (Rust/Numba); sharded workers; reprice only on market ticks (cash flows are static). Constant-elasticity demand is an assumption: decisions use the empirical step curve, the fit is a summary.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5) for design, code and tests; Hypothesis/pytest as independent checkers.
**Flaws found and fixed:**
1. *Subtle day-count bug.* AI-written 30E/360 ISDA gave −2 days for a zero-length interval on a Feb month-end (D1→30, D2 left at 28). A Hypothesis property found it; fix: return 0 for equal dates.
2. *Over-confident statistics.* AI used OLS standard errors for the elasticity CI; a 20-seed test showed the "95%" interval covered the truth 3/20 times (cumulative points are autocorrelated). Replaced by an order bootstrap (≥15/20 asserted).
3. *Wrong oracle from memory.* A recalled textbook price (107.7951) disagreed with the engine; a closed-form annuity gave 107.79458, so the constant was wrong. Oracles are now computed independently.
4. *Performance misdiagnosis.* Multiprocessing gave no speed-up; profiling showed pickling the memoised schedule cost as much as rebuilding it. Dropping it in `__getstate__` fixed it.
