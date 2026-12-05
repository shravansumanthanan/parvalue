"""Stateless QuantLib adapter for calendars, schedules, and day-count fractions.

All QuantLib calls share a single module-level RLock (_QL_LOCK) to protect
against process-global C++ singletons (Settings.evaluationDate, IndexManager).
No QuantLib types escape this module boundary.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import QuantLib as ql

from parvalue.models import (
    BusinessDayConvention,
    CalendarName,
    DayCount,
    Frequency,
    StubType,
    TermSheet,
)

_QL_LOCK = threading.RLock()


@dataclass(frozen=True)
class SchedulePeriod:
    period: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    alpha: float


def to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def from_ql_date(qd: ql.Date) -> date:
    return date(qd.year(), qd.month(), qd.dayOfMonth())


def get_ql_calendar(name: CalendarName) -> ql.Calendar:
    mapping = {
        CalendarName.INDIA: ql.India(),
        CalendarName.TARGET: ql.TARGET(),
        CalendarName.US: ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        CalendarName.UK: ql.UnitedKingdom(),
        CalendarName.NULL: ql.NullCalendar(),
    }
    return mapping[name]


def get_ql_bdc(bdc: BusinessDayConvention) -> int:
    mapping = {
        BusinessDayConvention.FOLLOWING: ql.Following,
        BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
        BusinessDayConvention.PRECEDING: ql.Preceding,
        BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
    }
    return mapping[bdc]


def get_ql_frequency(freq: Frequency) -> int:
    mapping = {
        Frequency.ANNUAL: ql.Annual,
        Frequency.SEMI_ANNUAL: ql.Semiannual,
        Frequency.QUARTERLY: ql.Quarterly,
        Frequency.MONTHLY: ql.Monthly,
    }
    return mapping[freq]


def get_ql_day_counter(dc: DayCount, schedule: ql.Schedule | None = None) -> ql.DayCounter:
    if dc == DayCount.ACT_ACT_ISDA:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if dc == DayCount.ACT_ACT_ICMA:
        if schedule is not None:
            return ql.ActualActual(ql.ActualActual.ISMA, schedule)
        return ql.ActualActual(ql.ActualActual.ISMA)
    if dc == DayCount.ACT_365F:
        return ql.Actual365Fixed()
    if dc == DayCount.ACT_360:
        return ql.Actual360()
    if dc == DayCount.THIRTY_360_US:
        return ql.Thirty360(ql.Thirty360.USA)
    if dc == DayCount.THIRTY_E_360:
        return ql.Thirty360(ql.Thirty360.European)
    if dc == DayCount.THIRTY_E_360_ISDA:
        return ql.Thirty360(ql.Thirty360.ISDA)
    raise ValueError(f"Unsupported DayCount: {dc}")


def _build_ql_schedule_unlocked(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    calendar_name: CalendarName,
    bdc: BusinessDayConvention,
    end_of_month: bool,
    stub_type: StubType,
) -> ql.Schedule:
    cal = get_ql_calendar(calendar_name)
    ql_bdc = get_ql_bdc(bdc)
    ql_freq = get_ql_frequency(frequency)
    tenor = ql.Period(ql_freq)

    is_backward = stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT)
    rule = ql.DateGeneration.Backward if is_backward else ql.DateGeneration.Forward

    sched = ql.Schedule(
        to_ql_date(issue_date),
        to_ql_date(maturity_date),
        tenor,
        cal,
        ql_bdc,
        ql_bdc,
        rule,
        end_of_month,
    )

    dates = list(sched)
    n_periods = len(dates) - 1
    if n_periods >= 2:
        if stub_type == StubType.LONG_FRONT and not sched.isRegular(1):
            dates = [dates[0]] + dates[2:]
            return ql.Schedule(dates, cal, ql_bdc, ql_bdc, tenor, rule, end_of_month)
        elif stub_type == StubType.LONG_BACK and not sched.isRegular(n_periods):
            dates = dates[:-2] + [dates[-1]]
            return ql.Schedule(dates, cal, ql_bdc, ql_bdc, tenor, rule, end_of_month)

    return sched


@lru_cache(maxsize=4096)
def _cached_schedule_periods(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    day_count: DayCount,
    calendar_name: CalendarName,
    bdc: BusinessDayConvention,
    end_of_month: bool,
    stub_type: StubType,
) -> tuple[SchedulePeriod, ...]:
    with _QL_LOCK:
        sched = _build_ql_schedule_unlocked(
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=frequency,
            calendar_name=calendar_name,
            bdc=bdc,
            end_of_month=end_of_month,
            stub_type=stub_type,
        )
        dc = get_ql_day_counter(day_count, sched)
        cal = get_ql_calendar(calendar_name)
        ql_bdc = get_ql_bdc(bdc)
        tenor = ql.Period(get_ql_frequency(frequency))
        dates = list(sched)
        n = len(dates) - 1
        periods: list[SchedulePeriod] = []

        for i in range(n):
            d_start = dates[i]
            d_end = dates[i + 1]
            # Reference period for ACT/ACT ICMA stubs
            if i == 0 and stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
                ref_end = d_end
                ref_start = cal.advance(d_end, -tenor, ql_bdc, end_of_month)
            elif i == n - 1 and stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
                ref_start = d_start
                ref_end = cal.advance(d_start, tenor, ql_bdc, end_of_month)
            else:
                ref_start = d_start
                ref_end = d_end

            if day_count == DayCount.ACT_ACT_ICMA:
                alpha = float(dc.yearFraction(d_start, d_end))
            else:
                alpha = float(dc.yearFraction(d_start, d_end, ref_start, ref_end))
            periods.append(
                SchedulePeriod(
                    period=i + 1,
                    accrual_start=from_ql_date(d_start),
                    accrual_end=from_ql_date(d_end),
                    payment_date=from_ql_date(d_end),
                    ref_start=from_ql_date(ref_start),
                    ref_end=from_ql_date(ref_end),
                    alpha=alpha,
                )
            )
        return tuple(periods)


def build_schedule(term_sheet: TermSheet) -> tuple[SchedulePeriod, ...]:
    """Build deterministic adjusted schedule periods with per-period year fractions."""
    return _cached_schedule_periods(
        issue_date=term_sheet.issue_date,
        maturity_date=term_sheet.maturity_date,
        frequency=term_sheet.frequency,
        day_count=term_sheet.day_count,
        calendar_name=term_sheet.calendar,
        bdc=term_sheet.business_day,
        end_of_month=term_sheet.end_of_month,
        stub_type=term_sheet.stub_type,
    )


def year_fraction(
    start_date: date,
    end_date: date,
    day_count: DayCount,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """Compute stateless day-count year fraction between two dates."""
    if end_date <= start_date:
        return 0.0
    with _QL_LOCK:
        dc = get_ql_day_counter(day_count)
        qd1 = to_ql_date(start_date)
        qd2 = to_ql_date(end_date)
        qr1 = to_ql_date(ref_start) if ref_start is not None else qd1
        qr2 = to_ql_date(ref_end) if ref_end is not None else qd2
        return float(dc.yearFraction(qd1, qd2, qr1, qr2))


def schedule_year_fraction(
    term_sheet: TermSheet,
    start_date: date,
    end_date: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """Compute day-count year fraction using the term sheet's schedule (exact for ACT/ACT ICMA)."""
    if end_date <= start_date:
        return 0.0
    if term_sheet.day_count != DayCount.ACT_ACT_ICMA:
        return year_fraction(start_date, end_date, term_sheet.day_count, ref_start, ref_end)
    with _QL_LOCK:
        sched = _build_ql_schedule_unlocked(
            issue_date=term_sheet.issue_date,
            maturity_date=term_sheet.maturity_date,
            frequency=term_sheet.frequency,
            calendar_name=term_sheet.calendar,
            bdc=term_sheet.business_day,
            end_of_month=term_sheet.end_of_month,
            stub_type=term_sheet.stub_type,
        )
        qd1 = to_ql_date(start_date)
        qd2 = to_ql_date(end_date)
        if qd1 < sched.startDate() or qd2 > sched.endDate():
            dc_unbounded = get_ql_day_counter(DayCount.ACT_ACT_ICMA)
            qr1 = to_ql_date(ref_start) if ref_start is not None else qd1
            qr2 = to_ql_date(ref_end) if ref_end is not None else qd2
            return float(dc_unbounded.yearFraction(qd1, qd2, qr1, qr2))
        dc = get_ql_day_counter(DayCount.ACT_ACT_ICMA, sched)
        return float(dc.yearFraction(qd1, qd2))


def adjust_date(d: date, calendar_name: CalendarName, bdc: BusinessDayConvention) -> date:
    """Adjust a single date according to calendar and business-day convention."""
    with _QL_LOCK:
        cal = get_ql_calendar(calendar_name)
        return from_ql_date(cal.adjust(to_ql_date(d), get_ql_bdc(bdc)))
