"""Independent QuantLib differential reference oracle under shared _QL_LOCK."""

from __future__ import annotations

import QuantLib as ql

from parvalue.conventions import (
    _QL_LOCK,
    _build_ql_schedule_unlocked,
    get_ql_bdc,
    get_ql_calendar,
    get_ql_day_counter,
    get_ql_frequency,
    to_ql_date,
)
from parvalue.models import BondType, DayCount, MarketCurve, TermSheet


def price_with_quantlib_oracle(term_sheet: TermSheet, curve: MarketCurve) -> float | None:
    """Compute reference clean price via QuantLib bond engine when flat_yield is provided.

    Returns None for custom Step-Up / Amortizing structures or curve-only inputs where
    QuantLib's vanilla FixedRateBond / ZeroCouponBond / FloatingRateBond do not apply.
    """
    if curve.flat_yield is None:
        return None
    if term_sheet.bond_type in (BondType.STEP_UP, BondType.AMORTIZING):
        return None

    with _QL_LOCK:
        prev_eval_date = ql.Settings.instance().evaluationDate
        try:
            ql_settle = to_ql_date(term_sheet.settlement_date)
            ql.Settings.instance().evaluationDate = ql_settle

            cal = get_ql_calendar(term_sheet.calendar)
            bdc = get_ql_bdc(term_sheet.business_day)

            if term_sheet.bond_type == BondType.ZERO_COUPON:
                dc = get_ql_day_counter(term_sheet.day_count)
                ir = ql.InterestRate(
                    curve.flat_yield,
                    dc,
                    ql.Compounded,
                    get_ql_frequency(term_sheet.frequency),
                )
                adj_mat = cal.adjust(to_ql_date(term_sheet.maturity_date), bdc)
                return float(term_sheet.face_value * ir.discountFactor(ql_settle, adj_mat))

            if term_sheet.bond_type == BondType.FIXED:
                sched = _build_ql_schedule_unlocked(
                    issue_date=term_sheet.issue_date,
                    maturity_date=term_sheet.maturity_date,
                    frequency=term_sheet.frequency,
                    calendar_name=term_sheet.calendar,
                    bdc=term_sheet.business_day,
                    end_of_month=term_sheet.end_of_month,
                    stub_type=term_sheet.stub_type,
                )
                if term_sheet.day_count == DayCount.ACT_ACT_ICMA and ql_settle < sched.startDate():
                    return None
                dc = get_ql_day_counter(term_sheet.day_count, sched)
                bond = ql.FixedRateBond(
                    0,
                    term_sheet.face_value,
                    sched,
                    [term_sheet.coupon_rate],
                    dc,
                    bdc,
                    term_sheet.face_value,
                    to_ql_date(term_sheet.issue_date),
                )
                return float(
                    bond.cleanPrice(
                        curve.flat_yield,
                        dc,
                        ql.Compounded,
                        get_ql_frequency(term_sheet.frequency),
                        ql_settle,
                    )
                )

            return None
        finally:
            ql.Settings.instance().evaluationDate = prev_eval_date
