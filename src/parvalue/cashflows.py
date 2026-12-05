"""Deterministic cash-flow schedule generator for all 5 bond structures."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from parvalue.conventions import (
    SchedulePeriod,
    adjust_date,
    build_schedule,
    schedule_year_fraction,
    year_fraction,
)
from parvalue.models import BondType, CashFlowRow, MarketCurve, TermSheet


@dataclass(frozen=True)
class NormalizedCashFlows:
    rows: tuple[CashFlowRow, ...]
    accrued_interest: float
    current_period_remaining_alpha: float
    current_period_full_alpha: float
    current_period_index: int


class CashFlowValidationError(ValueError):
    """Raised when adjusted payment dates make a term sheet unpriceable."""


def _resolve_step_rate(term_sheet: TermSheet, accrual_start: date) -> float:
    if not term_sheet.step_schedule:
        return term_sheet.coupon_rate
    sorted_steps = sorted(term_sheet.step_schedule, key=lambda s: s.effective_date)
    rate = term_sheet.coupon_rate
    for step in sorted_steps:
        if accrual_start >= step.effective_date:
            rate = step.rate
        else:
            break
    return rate


def _resolve_amortization_map(
    term_sheet: TermSheet,
    periods: tuple[SchedulePeriod, ...],
) -> dict[int, float]:
    """Map 1-based period index -> principal redemption amount."""
    if term_sheet.bond_type != BondType.AMORTIZING or not term_sheet.amortization_schedule:
        return {periods[-1].period: term_sheet.face_value}

    redemptions: dict[int, float] = {p.period: 0.0 for p in periods}
    allocated = 0.0
    for entry in term_sheet.amortization_schedule:
        amt = term_sheet.face_value * entry.redemption_pct
        # Assign to the first period whose payment_date >= entry.payment_date, else maturity
        target_period = periods[-1].period
        for p in periods:
            if p.payment_date >= entry.payment_date:
                target_period = p.period
                break
        redemptions[target_period] += amt
        allocated += amt

    remainder = max(0.0, term_sheet.face_value - allocated)
    redemptions[periods[-1].period] += remainder
    return redemptions


def generate_cashflows(
    term_sheet: TermSheet, curve: MarketCurve | None = None
) -> NormalizedCashFlows:
    """Generate deterministic cash-flow rows from settlement_date through maturity_date."""
    settlement = term_sheet.settlement_date

    if term_sheet.bond_type == BondType.ZERO_COUPON:
        adj_maturity = adjust_date(
            term_sheet.maturity_date,
            term_sheet.calendar,
            term_sheet.business_day,
        )
        if adj_maturity <= settlement:
            raise CashFlowValidationError(
                "settlement_date must be before the adjusted maturity payment date"
            )
        alpha = year_fraction(settlement, adj_maturity, term_sheet.day_count)
        row = CashFlowRow(
            period=1,
            accrual_start=settlement,
            accrual_end=adj_maturity,
            payment_date=adj_maturity,
            alpha=alpha,
            coupon_rate=0.0,
            coupon_amount=0.0,
            principal_amount=term_sheet.face_value,
            total_cashflow=term_sheet.face_value,
            remaining_notional=0.0,
        )
        return NormalizedCashFlows(
            rows=(row,),
            accrued_interest=0.0,
            current_period_remaining_alpha=alpha,
            current_period_full_alpha=alpha if alpha > 0.0 else 1.0,
            current_period_index=0,
        )

    periods = build_schedule(term_sheet)
    redemption_map = _resolve_amortization_map(term_sheet, periods)

    remaining_notional = term_sheet.face_value
    rows: list[CashFlowRow] = []
    accrued_interest = 0.0
    first_future_full_alpha = 1.0
    first_future_rem_alpha = 1.0
    found_first_future = False

    fwd_rate = curve.forward_rate if (curve and curve.forward_rate is not None) else 0.05
    reset_rate = (
        curve.current_reset_rate if (curve and curve.current_reset_rate is not None) else fwd_rate
    )

    for _idx, p in enumerate(periods):
        if term_sheet.bond_type == BondType.FLOATING:
            is_current = p.accrual_start <= settlement < p.accrual_end
            base_rate = reset_rate if is_current else fwd_rate
            rate = base_rate + term_sheet.spread
        elif term_sheet.bond_type == BondType.STEP_UP:
            rate = _resolve_step_rate(term_sheet, p.accrual_start)
        else:
            rate = term_sheet.coupon_rate

        coupon_amt = remaining_notional * rate * p.alpha
        principal_amt = redemption_map.get(p.period, 0.0)
        next_notional = max(0.0, remaining_notional - principal_amt)

        if p.payment_date > settlement:
            if not found_first_future:
                found_first_future = True
                if p.accrual_start < settlement < p.accrual_end:
                    accrued_alpha = schedule_year_fraction(
                        term_sheet,
                        p.accrual_start,
                        settlement,
                        ref_start=p.ref_start,
                        ref_end=p.ref_end,
                    )
                    accrued_interest = remaining_notional * rate * accrued_alpha
                    rem_alpha = max(0.0, p.alpha - accrued_alpha)
                    first_future_full_alpha = p.alpha if p.alpha > 0.0 else 1.0
                    first_future_rem_alpha = rem_alpha
                else:
                    accrued_interest = 0.0
                    first_future_full_alpha = p.alpha if p.alpha > 0.0 else 1.0
                    if settlement < p.accrual_start:
                        first_future_rem_alpha = schedule_year_fraction(
                            term_sheet,
                            settlement,
                            p.accrual_end,
                            ref_start=p.ref_start,
                            ref_end=p.ref_end,
                        )
                    else:
                        first_future_rem_alpha = p.alpha

            rows.append(
                CashFlowRow(
                    period=p.period,
                    accrual_start=p.accrual_start,
                    accrual_end=p.accrual_end,
                    payment_date=p.payment_date,
                    alpha=p.alpha,
                    coupon_rate=rate,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_cashflow=coupon_amt + principal_amt,
                    remaining_notional=next_notional,
                )
            )

        remaining_notional = next_notional

    return NormalizedCashFlows(
        rows=tuple(rows),
        accrued_interest=accrued_interest,
        current_period_remaining_alpha=first_future_rem_alpha,
        current_period_full_alpha=first_future_full_alpha,
        current_period_index=0,
    )
