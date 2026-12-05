"""API integration tests and automated UI anti-pattern guardrails."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from parvalue.api import app

client = TestClient(app)


def test_api_health_and_workstation_routes() -> None:
    assert client.get("/api/health").json() == {"status": "ok"}

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "ParValue Workstation" in html_resp.text

    price_resp = client.post(
        "/api/price",
        json={
            "term_sheet": {
                "bond_id": "API-01",
                "bond_type": "FIXED",
                "issue_date": "2024-02-10",
                "maturity_date": "2029-07-15",
                "settlement_date": "2024-04-03",
                "coupon_rate": 0.0725,
                "day_count": "ACT/ACT ICMA",
            },
            "curve": {"valuation_date": "2024-04-03", "flat_yield": 0.075},
            "baseline_day_count": "30/360 US",
        },
    )
    assert price_resp.status_code == 200
    body = price_resp.json()
    assert abs(body["oracle_diff"]) < 1e-10
    assert body["baseline_clean_price"] is not None

    bad_resp = client.post(
        "/api/price",
        json={
            "term_sheet": {
                "issue_date": "2029-01-01",
                "maturity_date": "2024-01-01",
                "settlement_date": "2025-01-01",
            },
            "curve": {"valuation_date": "2025-01-01", "flat_yield": 0.07},
        },
    )
    assert bad_resp.status_code == 422

    auc_resp = client.post(
        "/api/auction/clear",
        json={
            "term_sheet": {
                "issue_date": "2024-01-15",
                "maturity_date": "2029-01-15",
                "settlement_date": "2024-04-03",
                "coupon_rate": 0.0725,
            },
            "curve": {"valuation_date": "2024-04-03", "flat_yield": 0.0725},
            "supply_amount": 300.0,
            "bids": [
                {"bidder_id": "A", "yield_rate": 0.071, "quantity": 200.0},
                {"bidder_id": "B", "yield_rate": 0.073, "quantity": 250.0},
            ],
        },
    )
    assert auc_resp.status_code == 200
    assert auc_resp.json()["cleared"] is True

    # SolverConvergenceError -> HTTP 422 (clearing price exceeds bracket bound)
    solver_err_resp = client.post(
        "/api/auction/clear",
        json={
            "term_sheet": {
                "issue_date": "2024-01-15",
                "maturity_date": "2029-01-15",
                "settlement_date": "2024-04-03",
                "coupon_rate": 0.0725,
            },
            "curve": {"valuation_date": "2024-04-03", "flat_yield": 0.0725},
            "supply_amount": 0.0001,
            "parametric_curve": {
                "base_quantity": 100.0,
                "reference_price": 1e12,
                "elasticity": -0.1,
            },
        },
    )
    assert solver_err_resp.status_code == 422
    assert "detail" in solver_err_resp.json()


def test_zero_coupon_rejects_settlement_after_adjusted_payment_date() -> None:
    term_sheet = {
        "bond_type": "ZERO_COUPON",
        "issue_date": "2024-01-01",
        "maturity_date": "2024-03-31",
        "settlement_date": "2024-03-30",
        "coupon_rate": 0.0,
        "business_day": "PRECEDING",
        "calendar": "US",
        "day_count": "ACT/365F",
    }
    curve = {"valuation_date": "2024-03-30", "flat_yield": 0.05}

    price_response = client.post("/api/price", json={"term_sheet": term_sheet, "curve": curve})
    assert price_response.status_code == 422
    assert "adjusted maturity payment date" in price_response.json()["detail"]

    auction_response = client.post(
        "/api/auction/clear",
        json={
            "term_sheet": term_sheet,
            "curve": curve,
            "supply_amount": 100.0,
            "bids": [{"bidder_id": "A", "yield_rate": 0.05, "quantity": 100.0}],
        },
    )
    assert auction_response.status_code == 422

    term_sheet["settlement_date"] = "2024-03-27"
    valid_response = client.post("/api/price", json={"term_sheet": term_sheet, "curve": curve})
    assert valid_response.status_code == 200
    assert valid_response.json()["cashflows"][0]["payment_date"] == "2024-03-28"


def test_ui_guardrails_no_banned_patterns() -> None:
    html_path = Path(__file__).resolve().parents[1] / "src" / "parvalue" / "static" / "index.html"
    content = html_path.read_text(encoding="utf-8")

    banned_literals = [
        "#ffffff",
        "#fff;",
        "linear-gradient",
        "radial-gradient",
        "box-shadow",
        "backdrop-filter",
        "@keyframes",
        "lucide",
        "—",  # em dash banned in UI
    ]
    lower = content.lower()
    for token in banned_literals:
        assert token.lower() not in lower, f"Banned UI pattern found: {token}"

    for font_name in ("inter", "geist", "space grotesk"):
        assert not re.search(rf"\b{font_name}\b", lower), f"Banned font found: {font_name}"

    # Ensure offline vendored ECharts is used, no external CDN script tags
    assert "/static/echarts.min.js" in content
    assert not re.search(r"https?://", content), "External URL found in offline workstation HTML"
