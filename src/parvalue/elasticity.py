"""Yield-driven bookbuilding, auction clearing, and price elasticity of demand."""

from __future__ import annotations

import numpy as np

from parvalue.models import (
    AuctionRequest,
    AuctionResult,
    AuctionType,
    BidAllocation,
    ParametricDemandCurve,
)
from parvalue.pricing import price_yields_batch, solve_ytm


def parametric_demand_quantity(curve: ParametricDemandCurve, price: float) -> float:
    """Constant-elasticity demand function Q(P) = Q0 * (P / P0)^epsilon."""
    if price <= 0.0:
        raise ValueError("price must be > 0 for parametric demand")
    return float(curve.base_quantity * ((price / curve.reference_price) ** curve.elasticity))


def parametric_clearing_price(curve: ParametricDemandCurve, supply: float) -> float:
    """Analytical clearing price P* solving Q(P*) = supply."""
    if supply <= 0.0:
        raise ValueError("supply must be > 0")
    return float(
        curve.reference_price * ((supply / curve.base_quantity) ** (1.0 / curve.elasticity))
    )


def _discrete_demand_at_price(
    bid_prices: np.ndarray,
    bid_quantities: np.ndarray,
    target_price: float,
) -> float:
    """Total quantity demanded at or above target_price."""
    mask = bid_prices >= (target_price - 1e-10)
    return float(np.sum(bid_quantities[mask]))


def _compute_arc_elasticity(
    request: AuctionRequest,
    clearing_yield: float,
    bid_prices: np.ndarray,
    bid_quantities: np.ndarray,
) -> float | None:
    """Compute midpoint arc elasticity over +/- elasticity_window_bps around clearing_yield."""
    dy = request.elasticity_window_bps * 1e-4
    freq = int(request.term_sheet.frequency)
    y_lo = max(clearing_yield - dy, -float(freq) + 1e-3)
    y_hi = clearing_yield + dy

    prices, _ = price_yields_batch(
        request.term_sheet,
        np.array([y_lo, y_hi], dtype=np.float64),
        curve=request.curve,
    )
    p_hi, p_lo = float(prices[0]), float(prices[1])
    if p_hi <= 0.0 or p_lo <= 0.0 or abs(p_hi - p_lo) < 1e-12:
        return None

    q_at_p_hi = _discrete_demand_at_price(bid_prices, bid_quantities, p_hi)
    q_at_p_lo = _discrete_demand_at_price(bid_prices, bid_quantities, p_lo)

    q_mid = 0.5 * (q_at_p_hi + q_at_p_lo)
    p_mid = 0.5 * (p_hi + p_lo)
    if q_mid <= 0.0 or p_mid <= 0.0:
        return None

    dq_rel = (q_at_p_hi - q_at_p_lo) / q_mid
    dp_rel = (p_hi - p_lo) / p_mid
    if abs(dp_rel) < 1e-15:
        return None
    return float(dq_rel / dp_rel)


def clear_auction(request: AuctionRequest) -> AuctionResult:
    """Clear a primary bond auction in clean-price space with pro-rata marginal tie-breaking."""
    # Parametric-only mode when no discrete bids are supplied
    if not request.bids and request.parametric_curve is not None:
        p_star = parametric_clearing_price(request.parametric_curve, request.supply_amount)
        y_star = solve_ytm(request.term_sheet, p_star, curve=request.curve)
        _, dirty_arr = price_yields_batch(
            request.term_sheet, np.array([y_star], dtype=np.float64), curve=request.curve
        )
        p_dirty = float(dirty_arr[0])
        bench_y = request.curve.flat_yield if request.curve.flat_yield is not None else y_star
        concession_bps = (y_star - bench_y) * 1e4
        return AuctionResult(
            cleared=True,
            auction_type=request.auction_type,
            clearing_clean_price=p_star,
            clearing_dirty_price=p_dirty,
            clearing_yield=y_star,
            total_demand=request.supply_amount,
            allocated_amount=request.supply_amount,
            unallocated_amount=0.0,
            bid_to_cover=1.0,
            point_elasticity=float(request.parametric_curve.elasticity),
            arc_elasticity=float(request.parametric_curve.elasticity),
            weighted_avg_yield=y_star,
            issuer_concession_bps=float(concession_bps),
            allocations=(),
        )

    if not request.bids:
        return AuctionResult(
            cleared=False,
            auction_type=request.auction_type,
            clearing_clean_price=None,
            clearing_dirty_price=None,
            clearing_yield=None,
            total_demand=0.0,
            allocated_amount=0.0,
            unallocated_amount=request.supply_amount,
            bid_to_cover=0.0,
            point_elasticity=None,
            arc_elasticity=None,
            weighted_avg_yield=None,
            issuer_concession_bps=None,
            allocations=(),
        )

    # Filter by reserve_yield if set
    valid_bids = [
        b
        for b in request.bids
        if request.reserve_yield is None or b.yield_rate <= request.reserve_yield + 1e-12
    ]
    if not valid_bids:
        return AuctionResult(
            cleared=False,
            auction_type=request.auction_type,
            clearing_clean_price=None,
            clearing_dirty_price=None,
            clearing_yield=None,
            total_demand=0.0,
            allocated_amount=0.0,
            unallocated_amount=request.supply_amount,
            bid_to_cover=0.0,
            point_elasticity=None,
            arc_elasticity=None,
            weighted_avg_yield=None,
            issuer_concession_bps=None,
            allocations=(),
        )

    yields_arr = np.array([b.yield_rate for b in valid_bids], dtype=np.float64)
    clean_arr, dirty_arr = price_yields_batch(request.term_sheet, yields_arr, curve=request.curve)

    # Sort descending by clean_price (ascending yield_rate), deterministic tie-break by bidder_id
    indexed = sorted(
        zip(valid_bids, clean_arr, dirty_arr, strict=True),
        key=lambda item: (-float(item[1]), item[0].bidder_id),
    )

    sorted_prices = np.array([float(x[1]) for x in indexed], dtype=np.float64)
    sorted_qtys = np.array([float(x[0].quantity) for x in indexed], dtype=np.float64)
    total_demand = float(np.sum(sorted_qtys))
    supply = float(request.supply_amount)
    bid_to_cover = total_demand / supply

    # Under-subscribed case
    if total_demand < supply - 1e-9:
        cutoff_clean = float(sorted_prices[-1])
        cutoff_dirty = float(indexed[-1][2])
        cutoff_yield = float(indexed[-1][0].yield_rate)
        allocations = tuple(
            BidAllocation(
                bidder_id=b.bidder_id,
                yield_rate=b.yield_rate,
                clean_price=float(cp),
                requested_qty=b.quantity,
                allocated_qty=b.quantity,
                fill_ratio=1.0,
                clearing_price_paid=(
                    cutoff_clean if request.auction_type == AuctionType.UNIFORM else float(cp)
                ),
            )
            for b, cp, _ in indexed
        )
        wavg_yield = float(
            np.dot(yields_arr, np.array([b.quantity for b in valid_bids])) / total_demand
        )
        bench_y = request.curve.flat_yield if request.curve.flat_yield is not None else wavg_yield
        arc_e = _compute_arc_elasticity(request, cutoff_yield, sorted_prices, sorted_qtys)
        point_e = float(request.parametric_curve.elasticity) if request.parametric_curve else None
        return AuctionResult(
            cleared=False,
            auction_type=request.auction_type,
            clearing_clean_price=cutoff_clean,
            clearing_dirty_price=cutoff_dirty,
            clearing_yield=cutoff_yield,
            total_demand=total_demand,
            allocated_amount=total_demand,
            unallocated_amount=max(0.0, supply - total_demand),
            bid_to_cover=bid_to_cover,
            point_elasticity=point_e,
            arc_elasticity=arc_e,
            weighted_avg_yield=wavg_yield,
            issuer_concession_bps=(cutoff_yield - bench_y) * 1e4,
            allocations=allocations,
        )

    # Full clearing with pro-rata marginal tie-breaking
    cum_qty = 0.0
    cutoff_clean = float(sorted_prices[-1])
    cutoff_dirty = float(indexed[-1][2])
    cutoff_yield = float(indexed[-1][0].yield_rate)

    for b, cp, dp in indexed:
        cum_qty += b.quantity
        if cum_qty >= supply - 1e-9:
            cutoff_clean = float(cp)
            cutoff_dirty = float(dp)
            cutoff_yield = float(b.yield_rate)
            break

    strictly_above = [x for x in indexed if float(x[1]) > cutoff_clean + 1e-10]
    marginal_group = [x for x in indexed if abs(float(x[1]) - cutoff_clean) <= 1e-10]

    strict_qty = sum(x[0].quantity for x in strictly_above)
    remaining_for_marginal = max(0.0, supply - strict_qty)
    marginal_total = sum(x[0].quantity for x in marginal_group)
    marginal_fill = (
        min(1.0, remaining_for_marginal / marginal_total) if marginal_total > 0.0 else 0.0
    )

    alloc_list: list[BidAllocation] = []
    allocated_sum = 0.0
    weighted_y_num = 0.0

    for b, cp, _ in indexed:
        cp_f = float(cp)
        if cp_f > cutoff_clean + 1e-10:
            fill = 1.0
        elif abs(cp_f - cutoff_clean) <= 1e-10:
            fill = marginal_fill
        else:
            fill = 0.0

        alloc_qty = b.quantity * fill
        allocated_sum += alloc_qty
        weighted_y_num += alloc_qty * b.yield_rate
        paid = (
            cutoff_clean
            if (request.auction_type == AuctionType.UNIFORM and alloc_qty > 0.0)
            else (cp_f if alloc_qty > 0.0 else 0.0)
        )
        alloc_list.append(
            BidAllocation(
                bidder_id=b.bidder_id,
                yield_rate=b.yield_rate,
                clean_price=cp_f,
                requested_qty=b.quantity,
                allocated_qty=alloc_qty,
                fill_ratio=fill,
                clearing_price_paid=paid,
            )
        )

    wavg_yield = weighted_y_num / allocated_sum if allocated_sum > 0.0 else cutoff_yield
    bench_y = request.curve.flat_yield if request.curve.flat_yield is not None else wavg_yield
    arc_e = _compute_arc_elasticity(request, cutoff_yield, sorted_prices, sorted_qtys)
    point_e = float(request.parametric_curve.elasticity) if request.parametric_curve else None

    return AuctionResult(
        cleared=True,
        auction_type=request.auction_type,
        clearing_clean_price=cutoff_clean,
        clearing_dirty_price=cutoff_dirty,
        clearing_yield=cutoff_yield,
        total_demand=total_demand,
        allocated_amount=allocated_sum,
        unallocated_amount=max(0.0, supply - allocated_sum),
        bid_to_cover=bid_to_cover,
        point_elasticity=point_e,
        arc_elasticity=arc_e,
        weighted_avg_yield=wavg_yield,
        issuer_concession_bps=(cutoff_yield - bench_y) * 1e4,
        allocations=tuple(alloc_list),
    )
