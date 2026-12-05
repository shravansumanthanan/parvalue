"""Property-based and deterministic invariant tests for ParValue pricing engine."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from parvalue.models import (
    AmortizationEntry,
    BondType,
    BusinessDayConvention,
    CalendarName,
    DayCount,
    Frequency,
    MarketCurve,
    StepCoupon,
    StubType,
    TermSheet,
    YieldCurvePoint,
)
from parvalue.pricing import SolverConvergenceError, price_bond, price_yields_batch, solve_ytm


@given(
    coupon=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
    yld=st.floats(min_value=0.005, max_value=0.18, allow_nan=False, allow_infinity=False),
    days_to_settle=st.integers(min_value=0, max_value=360),
    tenor_years=st.integers(min_value=2, max_value=10),
    day_count=st.sampled_from(list(DayCount)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    stub=st.sampled_from(list(StubType)),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    cal=st.sampled_from(list(CalendarName)),
)
@settings(max_examples=1000, deadline=None)
def test_hypothesis_quantlib_parity_and_core_invariants(
    coupon: float,
    yld: float,
    days_to_settle: int,
    tenor_years: int,
    day_count: DayCount,
    bdc: BusinessDayConvention,
    stub: StubType,
    freq: Frequency,
    cal: CalendarName,
) -> None:
    issue = date(2024, 2, 10)
    maturity = date(2024 + tenor_years, 7, 15)
    settle = issue + timedelta(days=days_to_settle)
    if settle >= maturity:
        settle = issue

    ts = TermSheet(
        bond_id="HYP-FIXED",
        bond_type=BondType.FIXED,
        issue_date=issue,
        maturity_date=maturity,
        settlement_date=settle,
        face_value=100.0,
        coupon_rate=coupon,
        frequency=freq,
        day_count=day_count,
        business_day=bdc,
        calendar=cal,
        end_of_month=True,
        stub_type=stub,
    )
    curve = MarketCurve(valuation_date=settle, flat_yield=yld)
    res1 = price_bond(ts, curve, include_oracle=True)
    res2 = price_bond(ts, curve, include_oracle=True)

    # 1. Deterministic repeatability
    assert res1.clean_price == res2.clean_price
    assert res1.dirty_price == res2.dirty_price

    # 2. Clean-dirty identity
    assert abs((res1.dirty_price - res1.clean_price) - res1.accrued_interest) < 1e-11

    # 3. QuantLib differential parity (when QuantLib schedule covers settlement_date)
    if res1.oracle_clean_price is not None:
        assert abs(res1.oracle_diff) < 1e-10

    # 4. YTM round-trip identity
    solved_y = solve_ytm(ts, res1.clean_price, curve=curve)
    assert abs(solved_y - yld) < 1e-8


def test_leap_year_eom_and_stubs() -> None:
    ts = TermSheet(
        bond_id="LEAP-EOM",
        bond_type=BondType.FIXED,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        settlement_date=date(2024, 5, 15),
        coupon_rate=0.07,
        day_count=DayCount.ACT_ACT_ISDA,
        business_day=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
        stub_type=StubType.SHORT_FRONT,
    )
    res = price_bond(
        ts, MarketCurve(valuation_date=date(2024, 5, 15), flat_yield=0.07), include_oracle=True
    )
    assert res.oracle_diff is not None
    assert abs(res.oracle_diff) < 1e-10


def test_all_five_bond_structures_and_taylor_consistency() -> None:
    settle = date(2024, 4, 3)
    curve = MarketCurve(
        valuation_date=settle,
        flat_yield=0.075,
        forward_rate=0.068,
        current_reset_rate=0.066,
        discount_margin=0.004,
    )
    bonds = [
        TermSheet(
            bond_id="FIXED",
            bond_type=BondType.FIXED,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=settle,
            coupon_rate=0.0725,
        ),
        TermSheet(
            bond_id="FLOATING",
            bond_type=BondType.FLOATING,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            settlement_date=settle,
            coupon_rate=0.0,
            spread=0.005,
        ),
        TermSheet(
            bond_id="ZERO",
            bond_type=BondType.ZERO_COUPON,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=settle,
            coupon_rate=0.0,
        ),
        TermSheet(
            bond_id="STEP",
            bond_type=BondType.STEP_UP,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=settle,
            coupon_rate=0.06,
            step_schedule=(StepCoupon(effective_date=date(2026, 1, 15), rate=0.08),),
        ),
        TermSheet(
            bond_id="AMORT",
            bond_type=BondType.AMORTIZING,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            settlement_date=settle,
            coupon_rate=0.075,
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2026, 1, 15), redemption_pct=0.25),
                AmortizationEntry(payment_date=date(2028, 1, 15), redemption_pct=0.25),
            ),
        ),
    ]

    dy = 0.0010  # 10 bps shock
    for ts in bonds:
        base = price_bond(ts, curve, include_oracle=True)
        if ts.bond_type in (BondType.FIXED, BondType.ZERO_COUPON):
            assert base.oracle_diff is not None
            assert abs(base.oracle_diff) < 1e-10
        if ts.bond_type == BondType.FLOATING:
            assert base.ytm is None
            assert base.discount_margin == pytest.approx(0.004)
            continue

        # Monotonicity & DV01/Convexity Taylor consistency
        _, dirty_arr = price_yields_batch(
            ts, np.array([0.075 - dy, 0.075 + dy], dtype=np.float64), curve=curve
        )
        assert dirty_arr[0] > base.dirty_price > dirty_arr[1]

        actual_dp = dirty_arr[1] - base.dirty_price
        taylor_dp = (
            -base.modified_duration * base.dirty_price * dy
            + 0.5 * base.convexity * base.dirty_price * (dy**2)
        )
        assert abs(actual_dp - taylor_dp) < 1e-4


def test_negative_yield_and_curve_interpolation() -> None:
    settle = date(2024, 4, 3)
    ts = TermSheet(
        bond_id="NEG-YTM",
        bond_type=BondType.ZERO_COUPON,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        settlement_date=settle,
        coupon_rate=0.0,
    )
    neg_curve = MarketCurve(valuation_date=settle, flat_yield=-0.015)
    res = price_bond(ts, neg_curve, include_oracle=True)
    assert res.clean_price > 100.0
    assert abs(res.oracle_diff) < 1e-10
    assert abs(solve_ytm(ts, res.clean_price) - (-0.015)) < 1e-10

    term_curve = MarketCurve(
        valuation_date=settle,
        points=(
            YieldCurvePoint(tenor_years=0.5, zero_rate=0.065),
            YieldCurvePoint(tenor_years=2.0, zero_rate=0.070),
            YieldCurvePoint(tenor_years=5.0, zero_rate=0.075),
        ),
    )
    res_curve = price_bond(ts, term_curve, include_oracle=False)
    assert 0.0 < res_curve.clean_price < 100.0

    with pytest.raises(SolverConvergenceError):
        solve_ytm(ts, -10.0)


def test_zero_forward_rate_matches_zero_flat_yield() -> None:
    settle = date(2024, 4, 3)
    ts = TermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        settlement_date=settle,
        coupon_rate=0.0725,
    )
    forward = price_bond(ts, MarketCurve(valuation_date=settle, forward_rate=0.0))
    flat = price_bond(ts, MarketCurve(valuation_date=settle, flat_yield=0.0))
    assert forward.clean_price == pytest.approx(flat.clean_price)
    assert forward.ytm == 0.0
