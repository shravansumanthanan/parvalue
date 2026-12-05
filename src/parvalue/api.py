"""FastAPI server for the ParValue Interactive Convention & Elasticity Explorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from parvalue.cashflows import CashFlowValidationError
from parvalue.elasticity import clear_auction, parametric_demand_quantity
from parvalue.models import (
    AuctionRequest,
    BusinessDayConvention,
    DayCount,
    MarketCurve,
    TermSheet,
)
from parvalue.pricing import SolverConvergenceError, price_bond, price_yields_batch

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="ParValue Fixed-Income Workstation", version="0.1.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(SolverConvergenceError)
@app.exception_handler(CashFlowValidationError)
def handle_pricing_error(
    _request: Request, exc: SolverConvergenceError | CashFlowValidationError
) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


class PriceApiRequest(BaseModel):
    term_sheet: TermSheet
    curve: MarketCurve
    baseline_day_count: DayCount | None = None
    baseline_business_day: BusinessDayConvention | None = None


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/price")
def api_price(req: PriceApiRequest) -> dict[str, Any]:
    primary = price_bond(req.term_sheet, req.curve, include_oracle=True)
    result: dict[str, Any] = primary.model_dump(mode="json")

    if req.baseline_day_count is not None or req.baseline_business_day is not None:
        base_ts = req.term_sheet.model_copy(
            update={
                "day_count": req.baseline_day_count or req.term_sheet.day_count,
                "business_day": req.baseline_business_day or req.term_sheet.business_day,
            }
        )
        baseline = price_bond(base_ts, req.curve, include_oracle=False)
        result["baseline_clean_price"] = baseline.clean_price
        result["clean_price_diff"] = primary.clean_price - baseline.clean_price
        result["baseline_cashflows"] = [cf.model_dump(mode="json") for cf in baseline.cashflows]
    else:
        result["baseline_clean_price"] = None
        result["clean_price_diff"] = 0.0
        result["baseline_cashflows"] = []

    return result


@app.post("/api/auction/clear")
def api_auction_clear(req: AuctionRequest) -> dict[str, Any]:
    res = clear_auction(req)
    out: dict[str, Any] = res.model_dump(mode="json")

    # Sample Q(P) curve for ECharts visualization
    curve_pts: list[dict[str, float]] = []
    if req.bids:
        valid = [
            b
            for b in req.bids
            if req.reserve_yield is None or b.yield_rate <= req.reserve_yield + 1e-12
        ]
        if valid:
            ys = np.array([b.yield_rate for b in valid], dtype=np.float64)
            ps, _ = price_yields_batch(req.term_sheet, ys, curve=req.curve)
            order = np.argsort(-ps)
            cum = 0.0
            for idx in order:
                cum += valid[int(idx)].quantity
                curve_pts.append(
                    {
                        "price": float(ps[int(idx)]),
                        "yield_pct": float(ys[int(idx)] * 100.0),
                        "quantity": float(cum),
                    }
                )
    elif req.parametric_curve is not None:
        p0 = req.parametric_curve.reference_price
        for p in np.linspace(p0 * 0.90, p0 * 1.10, 25):
            curve_pts.append(
                {
                    "price": float(p),
                    "yield_pct": 0.0,
                    "quantity": parametric_demand_quantity(req.parametric_curve, float(p)),
                }
            )
    out["demand_curve_points"] = curve_pts
    return out
