Submission Header: Problem 1 – High-Precision Bond Pricing Engine
Candidate Name: Shravan Sumanthanan
Institution & Roll Identifier: VIT Vellore | 23BCT0225
GitHub Repository Link: https://github.com/shravansumanthanan/parvalue
Target Commit Hash: resolve the frozen `submission` tag with `git rev-parse submission`.

## 1. Problem Definition

A bond price depends on the conventions and cash flows behind it. Settlement dates, day counts, holidays, stubs, and redemption schedules can change valuation. An issuance desk also needs a consistent way to translate yield bids into prices and allocate limited supply. ParValue addresses both through deterministic calculations and input validation.

## 2. Solution Approach with Use Case

Consider a desk issuing a five-year corporate bond.

1. Define the bond, settlement date, market curve, and pricing conventions.
2. Inspect clean price, accrued interest, cash flows, and the effect of changing a convention.
3. Enter the order book and issue size, then select uniform or multiple-price clearing.
4. Review the clearing price, stop-out yield, marginal allocations, and demand elasticity.

I chose QuantLib for dates and market conventions because errors in these rules undermine every downstream calculation. The engine converts its schedules into normalized cash flows, then uses NumPy and SciPy for valuation and yield solving. This concentrates convention complexity in one adapter and makes scenario calculations reusable across pricing and auctions. The trade-off is a dependency on QuantLib and synchronization around its global state.

## 3. User Interface Design

The FastAPI workstation presents pricing and bookbuilding as separate workflows. It displays cash-flow present values, convention differences, demand curves, and allocation details. Step-up coupons and amortization schedules can be edited. ECharts is vendored for offline use, and the README diagrams execution flow.

## 4. System Architecture & Technical Approach

Immutable Pydantic models validate the term sheet, curve, and bids at the boundary. The QuantLib adapter constructs convention-aware schedules under a shared reentrant lock. The cash-flow layer produces a common representation for fixed, floating, zero-coupon, step-up, and amortizing bonds.

For a flat yield, dirty price sums each cash flow discounted by (1 + y/f)^(-f*t), where f is compounding frequency and t reflects accrued period fractions. Clean price subtracts accrued interest. NumPy evaluates a yield-by-cash-flow matrix for scenario batches. Newton iteration solves yield, with adaptive Brent bracketing as a fallback. Auctions rank bid prices and pro-rate the marginal tie. QuantLib provides a reference comparison for supported fixed and zero-coupon flat-yield cases.

## 5. Invariants, Concurrency & Edge Conditions

Tests check clean–dirty consistency within 1e-11, fixed-bond reference parity within 1e-10 when the oracle applies, repeatability, yield round trips, price monotonicity, and duration/convexity consistency. Auction cases check supply conservation, a 50% marginal tie fill, empty and undersubscribed books, and both pricing mechanisms.

Hypothesis is configured for 1,000 fixed-bond examples varying coupon, yield, tenor, settlement, frequency, calendar, stub, and day count. Additional tests cover leap-year stubs, negative yields, zero forward rate, term-curve interpolation, and settlement after an adjusted zero-coupon payment. The API returns HTTP 422 for the latter. The shared lock protects QuantLib evaluation-date changes.

## 6. Empirical Benchmarks & Performance Metrics

On an Apple M1 MacBook Air with 8 GB RAM, macOS 26.5.1, Python 3.12.16, and locked dependencies, a 7.25% five-year fixed bond was priced across yields from 1% to 15%. Median times over five warmed runs were 1.055 ms for 10,000 and 9.766 ms for 100,000 scenarios. Setup is excluded. The seven-day-count fixed-bond demo showed maximum QuantLib difference 1.137e-13. All 11 tests and Ruff passed locally. These measurements precede the uncommitted zero-rate fix. No external performance baseline was measured.

## 7. Trade-Off Analysis & Scalability Limits

I prioritize convention correctness and traceability before throughput. QuantLib's shared lock serializes schedule and reference work, while caching reduces repeated setup and batch pricing uses NumPy. At 100,000 yields and 10 remaining payments, the float64 discount matrix alone occupies about 8 MB. Chunking yields would bound peak memory as workloads grow. Callable and puttable structures are outside the deterministic scope.

## 8. AI Assistance Audit Log

I used Antigravity during development to structure ideas, compare approaches, challenge assumptions, and refine implementation. I retained responsibility for problem framing, technical choices, and verification. An AI-assisted implementation checked settlement against stated maturity but missed a preceding business-day adjustment. For a March 30, 2024 settlement and March 31 maturity, payment adjusted to March 28 and QuantLib raised an error. The fix validates the adjusted payment date, and regression tests verify HTTP 422 for pricing and auction requests.
