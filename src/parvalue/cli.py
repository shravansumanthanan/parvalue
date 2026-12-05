"""Non-blocking CLI runner for end-to-end verification and throughput benchmarking."""

from __future__ import annotations

import sys
import time
from datetime import date

import numpy as np

from parvalue.elasticity import clear_auction
from parvalue.models import (
    AmortizationEntry,
    AuctionRequest,
    AuctionType,
    BondType,
    BusinessDayConvention,
    CalendarName,
    DayCount,
    Frequency,
    MarketCurve,
    ParametricDemandCurve,
    StepCoupon,
    StubType,
    TermSheet,
    YieldBid,
)
from parvalue.pricing import price_bond, price_yields_batch, solve_ytm


def main() -> int:
    t0 = time.perf_counter()
    print("=== ParValue High-Precision Bond Pricing & Elasticity Engine ===")

    val_date = date(2024, 4, 3)
    curve = MarketCurve(
        valuation_date=val_date,
        flat_yield=0.075,
        forward_rate=0.068,
        current_reset_rate=0.066,
        discount_margin=0.0045,
    )

    # 1. Structure & Day-Count Parity Matrix
    max_oracle_err = 0.0
    for dc in DayCount:
        ts = TermSheet(
            bond_id=f"BENCH-{dc.name}",
            bond_type=BondType.FIXED,
            issue_date=date(2024, 2, 10),
            maturity_date=date(2029, 7, 15),
            settlement_date=val_date,
            coupon_rate=0.0725,
            day_count=dc,
            business_day=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar=CalendarName.INDIA,
            stub_type=StubType.SHORT_FRONT,
        )
        res = price_bond(ts, curve, include_oracle=True)
        assert abs((res.dirty_price - res.clean_price) - res.accrued_interest) < 1e-12
        if res.oracle_diff is not None:
            max_oracle_err = max(max_oracle_err, abs(res.oracle_diff))
            assert abs(res.oracle_diff) < 1e-10, f"Oracle diff {res.oracle_diff} on {dc}"

    # Verify all 5 bond structures
    structures = [
        TermSheet(
            bond_id="FIXED-5Y",
            bond_type=BondType.FIXED,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=val_date,
            coupon_rate=0.0725,
        ),
        TermSheet(
            bond_id="FLOAT-3Y",
            bond_type=BondType.FLOATING,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            settlement_date=val_date,
            coupon_rate=0.0,
            spread=0.005,
        ),
        TermSheet(
            bond_id="ZERO-5Y",
            bond_type=BondType.ZERO_COUPON,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=val_date,
            coupon_rate=0.0,
        ),
        TermSheet(
            bond_id="STEP-5Y",
            bond_type=BondType.STEP_UP,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=val_date,
            coupon_rate=0.065,
            step_schedule=(
                StepCoupon(effective_date=date(2026, 1, 15), rate=0.075),
                StepCoupon(effective_date=date(2028, 1, 15), rate=0.085),
            ),
        ),
        TermSheet(
            bond_id="AMORT-5Y",
            bond_type=BondType.AMORTIZING,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=val_date,
            coupon_rate=0.075,
            frequency=Frequency.ANNUAL,
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2026, 1, 15), redemption_pct=0.25),
                AmortizationEntry(payment_date=date(2027, 1, 15), redemption_pct=0.25),
                AmortizationEntry(payment_date=date(2028, 1, 15), redemption_pct=0.25),
            ),
        ),
    ]
    print("\n[1/3] Bond Structure Valuation Summary:")
    for ts in structures:
        res = price_bond(ts, curve, include_oracle=True)
        ytm_rt = (
            solve_ytm(ts, res.clean_price, curve=curve)
            if ts.bond_type != BondType.FLOATING
            else None
        )
        if ytm_rt is not None:
            assert abs(ytm_rt - 0.075) < 1e-10
        print(
            f"  {ts.bond_id:<10} | Clean: {res.clean_price:8.4f} | Dirty: {res.dirty_price:8.4f} "
            f"| ModDur: {res.modified_duration:6.4f} | DV01: {res.dv01:7.5f}"
        )
    print(f"  Max QuantLib Oracle Parity Diff (7 day-counts): {max_oracle_err:.3e} (< 1e-10 PASS)")

    # 2. Vectorized Throughput Benchmark (10,000 scenarios)
    bench_ts = structures[0]
    shocks = np.linspace(0.01, 0.15, 10_000, dtype=np.float64)
    tb0 = time.perf_counter()
    clean_batch, dirty_batch = price_yields_batch(bench_ts, shocks)
    tb1 = time.perf_counter()
    elapsed_ms = (tb1 - tb0) * 1000.0
    throughput = 10_000.0 / (tb1 - tb0)
    assert np.all(np.diff(dirty_batch) < 0.0), "Price-yield monotonicity violated"
    print(
        f"\n[2/3] Vectorized Batch Benchmark: 10,000 scenarios in {elapsed_ms:.2f} ms "
        f"({throughput:,.0f} scenarios/sec)"
    )

    # 3. Auction Clearing & Price Elasticity of Demand
    bids = (
        YieldBid(bidder_id="DESK-A", yield_rate=0.0715, quantity=150.0),
        YieldBid(bidder_id="DESK-B", yield_rate=0.0725, quantity=200.0),
        YieldBid(bidder_id="DESK-C", yield_rate=0.0735, quantity=250.0),
        YieldBid(bidder_id="DESK-D", yield_rate=0.0735, quantity=250.0),
        YieldBid(bidder_id="DESK-E", yield_rate=0.0755, quantity=300.0),
    )
    auc = clear_auction(
        AuctionRequest(
            term_sheet=bench_ts,
            curve=curve,
            supply_amount=600.0,
            auction_type=AuctionType.UNIFORM,
            bids=bids,
            parametric_curve=ParametricDemandCurve(
                base_quantity=600.0, reference_price=100.0, elasticity=-1.85
            ),
        )
    )
    assert auc.cleared is True
    assert abs(auc.allocated_amount - 600.0) < 1e-8
    print(
        f"\n[3/3] Bookbuilding Auction Clearing (Uniform): "
        f"P*={auc.clearing_clean_price:.4f}, y*={auc.clearing_yield * 100:.2f}%, "
        f"BidToCover={auc.bid_to_cover:.2f}x, PointElasticity={auc.point_elasticity:.2f}"
    )

    total_s = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {total_s:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
