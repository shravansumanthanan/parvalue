"""Vectorized NumPy/SciPy bond pricing, YTM/DM solver, and analytical Greeks."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from parvalue.cashflows import NormalizedCashFlows, generate_cashflows
from parvalue.conventions import year_fraction
from parvalue.models import BondType, CashFlowRow, MarketCurve, PricingResult, TermSheet
from parvalue.oracle import price_with_quantlib_oracle


class SolverConvergenceError(RuntimeError):
    """Raised when YTM or Discount Margin root-finding fails to converge."""


def _period_exponents(cf: NormalizedCashFlows, freq: int) -> np.ndarray:
    """Compute per-period compounding exponents f * alpha_k from settlement."""
    if not cf.rows:
        return np.array([], dtype=np.float64)
    alphas = np.array([r.alpha for r in cf.rows], dtype=np.float64)
    alphas[0] = cf.current_period_remaining_alpha
    return np.cumsum(alphas) * float(freq)


def _discount_factors_from_yield(exponents: np.ndarray, y: float, freq: int) -> np.ndarray:
    base = 1.0 + y / float(freq)
    if base <= 0.0:
        raise SolverConvergenceError(f"Invalid yield {y:.6f}: 1 + y/f <= 0")
    return np.power(base, -exponents)


def _interpolate_curve_rates(tenors: np.ndarray, curve: MarketCurve) -> np.ndarray:
    pts = curve.points
    xs = np.array([p.tenor_years for p in pts], dtype=np.float64)
    ys = np.array([p.zero_rate for p in pts], dtype=np.float64)
    return np.interp(tenors, xs, ys)


def price_yields_batch(
    term_sheet: TermSheet,
    yields: np.ndarray,
    curve: MarketCurve | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batch pricing across a 1D array of yields.

    Returns (clean_prices, dirty_prices) as float64 arrays.
    """
    y_arr = np.asarray(yields, dtype=np.float64)
    cf = generate_cashflows(term_sheet, curve)
    if not cf.rows:
        zeros = np.zeros_like(y_arr, dtype=np.float64)
        return zeros, zeros

    freq = int(term_sheet.frequency)
    cashflows = np.array([r.total_cashflow for r in cf.rows], dtype=np.float64)
    exponents = _period_exponents(cf, freq)

    # Vectorized (N_scenarios, N_cashflows) discount matrix
    bases = 1.0 + y_arr[:, None] / float(freq)
    if np.any(bases <= 0.0):
        raise SolverConvergenceError("Batch contains yield <= -frequency")
    dfs = np.power(bases, -exponents[None, :])
    dirty = dfs @ cashflows
    clean = dirty - cf.accrued_interest
    return clean, dirty


def _dirty_price_and_derivs(
    cashflows: np.ndarray,
    exponents: np.ndarray,
    y: float,
    freq: int,
) -> tuple[float, float, float]:
    """Return (dirty_price, dP/dy, d2P/dy2) at yield y."""
    base = 1.0 + y / float(freq)
    if base <= 0.0:
        raise SolverConvergenceError(f"Invalid yield {y:.6f}: 1 + y/f <= 0")
    dfs = np.power(base, -exponents)
    p = float(np.dot(cashflows, dfs))
    dp_dy = float(np.dot(cashflows, (-exponents / (float(freq) * base)) * dfs))
    d2p_dy2 = float(
        np.dot(
            cashflows,
            (exponents * (exponents + 1.0) / ((float(freq) * base) ** 2)) * dfs,
        )
    )
    return p, dp_dy, d2p_dy2


def solve_ytm(
    term_sheet: TermSheet,
    target_clean_price: float,
    curve: MarketCurve | None = None,
    initial_guess: float = 0.06,
) -> float:
    """Solve for YTM using Newton-Raphson with adaptive brentq bracket fallback."""
    if target_clean_price <= 0.0 and term_sheet.bond_type != BondType.ZERO_COUPON:
        raise SolverConvergenceError(f"target_clean_price must be > 0, got {target_clean_price}")

    cf = generate_cashflows(term_sheet, curve)
    if not cf.rows:
        raise SolverConvergenceError("No future cash flows after settlement_date")

    target_dirty = target_clean_price + cf.accrued_interest
    if target_dirty <= 0.0:
        raise SolverConvergenceError(f"target_dirty must be > 0, got {target_dirty}")

    freq = int(term_sheet.frequency)
    cashflows = np.array([r.total_cashflow for r in cf.rows], dtype=np.float64)
    exponents = _period_exponents(cf, freq)

    # Fast Newton-Raphson pass
    y = max(initial_guess, -float(freq) + 1e-4)
    for _ in range(30):
        try:
            p, dp_dy, _ = _dirty_price_and_derivs(cashflows, exponents, y, freq)
        except SolverConvergenceError:
            break
        diff = p - target_dirty
        if abs(diff) < 1e-12:
            return float(y)
        if abs(dp_dy) < 1e-14:
            break
        step = diff / dp_dy
        y_next = y - step
        if 1.0 + y_next / float(freq) <= 0.0:
            break
        y = y_next

    # Adaptive brentq fallback
    def obj(rate: float) -> float:
        dfs = _discount_factors_from_yield(exponents, rate, freq)
        return float(np.dot(cashflows, dfs) - target_dirty)

    brackets = [
        (-0.50, 2.00),
        (-0.95, 10.0),
        (-float(freq) + 1e-4, 50.0),
    ]
    for lo, hi in brackets:
        lo_eff = max(lo, -float(freq) + 1e-4)
        try:
            f_lo = obj(lo_eff)
            f_hi = obj(hi)
            if f_lo * f_hi <= 0.0:
                return float(brentq(obj, lo_eff, hi, xtol=1e-12, maxiter=200))
        except (ValueError, SolverConvergenceError):
            continue

    raise SolverConvergenceError(
        f"YTM solver failed to bracket root for target_clean_price={target_clean_price}"
    )


def price_bond(
    term_sheet: TermSheet,
    curve: MarketCurve,
    include_oracle: bool = True,
) -> PricingResult:
    """Price a bond deterministically against MarketCurve and compute Greeks."""
    cf = generate_cashflows(term_sheet, curve)
    freq = int(term_sheet.frequency)
    cashflows = np.array([r.total_cashflow for r in cf.rows], dtype=np.float64)
    exponents = _period_exponents(cf, freq)

    if curve.flat_yield is not None:
        discount_rate = (
            curve.flat_yield + curve.discount_margin
            if term_sheet.bond_type == BondType.FLOATING
            else curve.flat_yield
        )
        dfs = _discount_factors_from_yield(exponents, discount_rate, freq)
        effective_yield = discount_rate
    elif curve.points:
        tenors = np.array(
            [
                year_fraction(term_sheet.settlement_date, r.payment_date, term_sheet.day_count)
                for r in cf.rows
            ],
            dtype=np.float64,
        )
        zero_rates = _interpolate_curve_rates(tenors, curve)
        if term_sheet.bond_type == BondType.FLOATING:
            zero_rates = zero_rates + curve.discount_margin
        dfs = np.power(1.0 + zero_rates / float(freq), -(tenors * float(freq)))
        dirty_tmp = float(np.dot(cashflows, dfs))
        clean_tmp = dirty_tmp - cf.accrued_interest
        effective_yield = solve_ytm(term_sheet, clean_tmp, curve=curve)
    else:
        base_rate = curve.forward_rate + curve.discount_margin
        dfs = _discount_factors_from_yield(exponents, base_rate, freq)
        effective_yield = base_rate

    pvs = cashflows * dfs
    dirty_price = float(np.sum(pvs))
    clean_price = dirty_price - cf.accrued_interest

    # Analytical Macaulay Duration, Modified Duration, DV01, Convexity at effective_yield
    _, dp_dy, d2p_dy2 = _dirty_price_and_derivs(cashflows, exponents, effective_yield, freq)
    if dirty_price > 0.0:
        mod_dur = -dp_dy / dirty_price
        mac_dur = mod_dur * (1.0 + effective_yield / float(freq))
        convexity = d2p_dy2 / dirty_price
        dv01 = mod_dur * dirty_price * 1e-4
    else:
        mod_dur = mac_dur = convexity = dv01 = 0.0

    updated_rows = tuple(
        CashFlowRow(
            period=r.period,
            accrual_start=r.accrual_start,
            accrual_end=r.accrual_end,
            payment_date=r.payment_date,
            alpha=r.alpha,
            coupon_rate=r.coupon_rate,
            coupon_amount=r.coupon_amount,
            principal_amount=r.principal_amount,
            total_cashflow=r.total_cashflow,
            remaining_notional=r.remaining_notional,
            discount_factor=float(df),
            present_value=float(pv),
        )
        for r, df, pv in zip(cf.rows, dfs, pvs, strict=True)
    )

    oracle_clean = price_with_quantlib_oracle(term_sheet, curve) if include_oracle else None
    oracle_diff = (clean_price - oracle_clean) if oracle_clean is not None else None

    ytm_out = None if term_sheet.bond_type == BondType.FLOATING else float(effective_yield)
    dm_out = float(curve.discount_margin) if term_sheet.bond_type == BondType.FLOATING else None

    return PricingResult(
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=cf.accrued_interest,
        ytm=ytm_out,
        discount_margin=dm_out,
        macaulay_duration=float(mac_dur),
        modified_duration=float(mod_dur),
        dv01=float(dv01),
        convexity=float(convexity),
        cashflows=updated_rows,
        oracle_clean_price=oracle_clean,
        oracle_diff=oracle_diff,
    )
