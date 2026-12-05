# ParValue

Frozen submission version: Git tag `submission`. Check it out with `git checkout submission`; run `git rev-parse submission` to obtain its exact commit SHA.

A deterministic, high-throughput fixed-income pricing and market-clearing engine for bond valuation, cash-flow schedule generation, day-count conventions, yield-curve discounting, and price elasticity of demand.

## Architecture & Execution Flow

```mermaid
flowchart LR
    UI[FastAPI workstation or CLI] --> Models[Validated term sheet and market curve]
    Models --> Conventions[QuantLib conventions and schedule]
    Conventions --> Cashflows[Normalized cash flows]
    Models --> Cashflows
    Cashflows --> Pricing[NumPy and SciPy pricing]
    Models --> Pricing
    Pricing --> Results[Prices, duration, DV01 and convexity]
    Pricing --> Auction[Auction clearing and elasticity]
    Models --> Auction
    Pricing --> Oracle[QuantLib reference comparison]
    Results --> UI
    Auction --> UI
    Oracle --> UI
```

The QuantLib adapter handles calendar and day-count rules. Pricing evaluates the resulting cash flows across yields, and the auction module clears bids against those prices. The reference comparison covers fixed and zero-coupon bonds with flat yields.

## Quick Start

Install Python 3.12 and `uv`, then run from the repository root. The first `uv run` installs the locked dependencies.

```bash
# Run end-to-end valuation, 10,000-scenario benchmark, and auction clearing (< 1s)
make run

# Run full invariant & 1,000-example Hypothesis differential test suite
make test

# Launch Interactive Convention & Elasticity Workstation at http://127.0.0.1:8000
make serve
```

## Reproducible Container Execution

```bash
docker build -t parvalue:latest .
docker run --rm -p 8000:8000 parvalue:latest
```

Open http://127.0.0.1:8000 to use the workstation.
