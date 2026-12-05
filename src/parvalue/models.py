"""Immutable Pydantic v2 domain models and single-source enums for ParValue."""

from __future__ import annotations

from datetime import date
from enum import Enum, IntEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BondType(str, Enum):
    FIXED = "FIXED"
    FLOATING = "FLOATING"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"


class DayCount(str, Enum):
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"


class BusinessDayConvention(str, Enum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    UNADJUSTED = "UNADJUSTED"


class CalendarName(str, Enum):
    INDIA = "INDIA"
    TARGET = "TARGET"
    US = "US"
    UK = "UK"
    NULL = "NULL"


class Frequency(IntEnum):
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class AuctionType(str, Enum):
    UNIFORM = "UNIFORM"
    MULTIPLE_PRICE = "MULTIPLE_PRICE"


class StepCoupon(BaseModel):
    model_config = ConfigDict(frozen=True)

    effective_date: date
    rate: float = Field(ge=-0.5, le=1.0)


class AmortizationEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    payment_date: date
    redemption_pct: float = Field(gt=0.0, le=1.0)


class TermSheet(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str = "BOND-001"
    bond_type: BondType = BondType.FIXED
    issue_date: date
    maturity_date: date
    settlement_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    coupon_rate: float = Field(default=0.0725, ge=-0.5, le=1.0)
    spread: float = Field(default=0.0, ge=-0.5, le=1.0)
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: CalendarName = CalendarName.INDIA
    end_of_month: bool = True
    stub_type: StubType = StubType.SHORT_FRONT
    step_schedule: tuple[StepCoupon, ...] = ()
    amortization_schedule: tuple[AmortizationEntry, ...] = ()

    @model_validator(mode="after")
    def _validate_dates_and_schedules(self) -> TermSheet:
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must be strictly before maturity_date")
        if self.settlement_date < self.issue_date or self.settlement_date >= self.maturity_date:
            raise ValueError(
                "settlement_date must satisfy issue_date <= settlement_date < maturity_date"
            )
        if self.bond_type == BondType.ZERO_COUPON and self.coupon_rate != 0.0:
            raise ValueError("ZERO_COUPON bond must have coupon_rate == 0.0")
        if self.amortization_schedule:
            total_pct = sum(item.redemption_pct for item in self.amortization_schedule)
            if total_pct > 1.0 + 1e-9:
                raise ValueError("amortization_schedule total redemption_pct cannot exceed 1.0")
            for item in self.amortization_schedule:
                if item.payment_date <= self.issue_date or item.payment_date > self.maturity_date:
                    raise ValueError(
                        "amortization payment_date must be in (issue_date, maturity_date]"
                    )
        return self


class YieldCurvePoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(ge=0.0, le=100.0)
    zero_rate: float = Field(ge=-0.5, le=2.0)


class MarketCurve(BaseModel):
    model_config = ConfigDict(frozen=True)

    valuation_date: date
    flat_yield: float | None = Field(default=None, ge=-0.5, le=2.0)
    points: tuple[YieldCurvePoint, ...] = ()
    forward_rate: float | None = Field(default=None, ge=-0.5, le=2.0)
    current_reset_rate: float | None = Field(default=None, ge=-0.5, le=2.0)
    discount_margin: float = Field(default=0.0, ge=-0.5, le=2.0)

    @model_validator(mode="after")
    def _validate_curve(self) -> MarketCurve:
        if self.flat_yield is None and not self.points and self.forward_rate is None:
            raise ValueError("MarketCurve requires flat_yield, points, or forward_rate")
        if len(self.points) > 1:
            tenors = [p.tenor_years for p in self.points]
            if tenors != sorted(tenors) or len(set(tenors)) != len(tenors):
                raise ValueError("MarketCurve points must have strictly increasing tenor_years")
        return self


class CashFlowRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    period: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    alpha: float
    coupon_rate: float
    coupon_amount: float
    principal_amount: float
    total_cashflow: float
    remaining_notional: float
    discount_factor: float = 1.0
    present_value: float = 0.0


class PricingResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float | None
    discount_margin: float | None
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    cashflows: tuple[CashFlowRow, ...]
    oracle_clean_price: float | None = None
    oracle_diff: float | None = None


class YieldBid(BaseModel):
    model_config = ConfigDict(frozen=True)

    bidder_id: str
    yield_rate: float = Field(ge=-0.5, le=2.0)
    quantity: float = Field(gt=0.0)


class ParametricDemandCurve(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_quantity: float = Field(gt=0.0)
    reference_price: float = Field(gt=0.0)
    elasticity: float = Field(lt=0.0)


class AuctionRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    term_sheet: TermSheet
    curve: MarketCurve
    supply_amount: float = Field(gt=0.0)
    auction_type: AuctionType = AuctionType.UNIFORM
    reserve_yield: float | None = Field(default=None, ge=-0.5, le=2.0)
    bids: tuple[YieldBid, ...] = ()
    parametric_curve: ParametricDemandCurve | None = None
    elasticity_window_bps: float = Field(default=25.0, gt=0.0, le=500.0)


class BidAllocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    bidder_id: str
    yield_rate: float
    clean_price: float
    requested_qty: float
    allocated_qty: float
    fill_ratio: float
    clearing_price_paid: float


class AuctionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    cleared: bool
    auction_type: AuctionType
    clearing_clean_price: float | None
    clearing_dirty_price: float | None
    clearing_yield: float | None
    total_demand: float
    allocated_amount: float
    unallocated_amount: float
    bid_to_cover: float
    point_elasticity: float | None
    arc_elasticity: float | None
    weighted_avg_yield: float | None
    issuer_concession_bps: float | None
    allocations: tuple[BidAllocation, ...]
