"""Tests for yield-driven bookbuilding, auction clearing, and price elasticity."""

from __future__ import annotations

from datetime import date

import pytest

from parvalue.elasticity import (
    clear_auction,
    parametric_clearing_price,
    parametric_demand_quantity,
)
from parvalue.models import (
    AuctionRequest,
    AuctionType,
    BondType,
    MarketCurve,
    ParametricDemandCurve,
    TermSheet,
    YieldBid,
)


def _sample_bond() -> TermSheet:
    return TermSheet(
        bond_id="AUC-5Y",
        bond_type=BondType.FIXED,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        settlement_date=date(2024, 4, 3),
        coupon_rate=0.0725,
    )


def test_uniform_vs_multiple_price_and_pro_rata_clearing() -> None:
    ts = _sample_bond()
    curve = MarketCurve(valuation_date=date(2024, 4, 3), flat_yield=0.0725)
    bids = (
        YieldBid(bidder_id="B1", yield_rate=0.0710, quantity=200.0),
        YieldBid(bidder_id="B2", yield_rate=0.0730, quantity=300.0),
        YieldBid(bidder_id="B3", yield_rate=0.0730, quantity=300.0),
        YieldBid(bidder_id="B4", yield_rate=0.0760, quantity=400.0),
    )
    uniform = clear_auction(
        AuctionRequest(
            term_sheet=ts,
            curve=curve,
            supply_amount=500.0,
            auction_type=AuctionType.UNIFORM,
            bids=bids,
        )
    )
    french = clear_auction(
        AuctionRequest(
            term_sheet=ts,
            curve=curve,
            supply_amount=500.0,
            auction_type=AuctionType.MULTIPLE_PRICE,
            bids=bids,
        )
    )
    assert uniform.cleared is True
    assert uniform.allocated_amount == pytest.approx(500.0)
    assert uniform.unallocated_amount == pytest.approx(0.0)
    assert uniform.bid_to_cover == pytest.approx(1200.0 / 500.0)
    assert uniform.clearing_yield == pytest.approx(0.0730)

    # B2 and B3 are tied at 7.30% for remaining 300 supply -> 50% each
    b2 = next(a for a in uniform.allocations if a.bidder_id == "B2")
    b3 = next(a for a in uniform.allocations if a.bidder_id == "B3")
    assert b2.fill_ratio == pytest.approx(0.5)
    assert b3.fill_ratio == pytest.approx(0.5)

    # Uniform proceeds <= Multiple-Price proceeds
    uni_proceeds = sum(a.allocated_qty * a.clearing_price_paid for a in uniform.allocations)
    fr_proceeds = sum(a.allocated_qty * a.clearing_price_paid for a in french.allocations)
    assert uni_proceeds <= fr_proceeds + 1e-9


def test_undersubscribed_and_empty_books_fail_gracefully() -> None:
    ts = _sample_bond()
    curve = MarketCurve(valuation_date=date(2024, 4, 3), flat_yield=0.0725)

    empty = clear_auction(AuctionRequest(term_sheet=ts, curve=curve, supply_amount=500.0, bids=()))
    assert empty.cleared is False
    assert empty.allocated_amount == 0.0
    assert empty.unallocated_amount == pytest.approx(500.0)

    under = clear_auction(
        AuctionRequest(
            term_sheet=ts,
            curve=curve,
            supply_amount=500.0,
            bids=(YieldBid(bidder_id="B1", yield_rate=0.0720, quantity=200.0),),
        )
    )
    assert under.cleared is False
    assert under.allocated_amount == pytest.approx(200.0)
    assert under.unallocated_amount == pytest.approx(300.0)
    assert under.bid_to_cover == pytest.approx(0.4)


def test_parametric_demand_curve_monotonicity_and_clearing() -> None:
    pdc = ParametricDemandCurve(base_quantity=500.0, reference_price=100.0, elasticity=-1.8)
    assert parametric_demand_quantity(pdc, 98.0) > parametric_demand_quantity(pdc, 102.0)
    p_star = parametric_clearing_price(pdc, 650.0)
    assert parametric_demand_quantity(pdc, p_star) == pytest.approx(650.0, rel=1e-9)

    ts = _sample_bond()
    curve = MarketCurve(valuation_date=date(2024, 4, 3), flat_yield=0.0725)
    res = clear_auction(
        AuctionRequest(
            term_sheet=ts,
            curve=curve,
            supply_amount=650.0,
            parametric_curve=pdc,
        )
    )
    assert res.cleared is True
    assert res.point_elasticity == pytest.approx(-1.8)
    assert res.clearing_clean_price == pytest.approx(p_star)
