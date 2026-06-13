"""
Data Generation Notice
======================
All data in this module is FULLY SYNTHETIC.

Generated from calibrated economic models based on:
- Published academic research on two-sided marketplace economics
- Industry benchmarks from marketplace platform annual reports
- Standard price elasticity ranges from economics literature (-0.5 to -2.5)
- CLV/churn benchmarks from SaaS and marketplace research
- Monte Carlo parameters calibrated to typical platform revenue distributions

No real user data, proprietary business data, or scraped data is used.
Every assumption is explicit and auditable in the functions below.

Author: Sherriff Abdul-Hamid | poverty360.org | github.com/S-ABDUL-AI
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MARKETS = {
    "Los Angeles": {
        "base_hosts": 12000,
        "base_guests": 85000,
        "avg_price": 195,
        "growth_rate": 0.08,
        "competition_index": 0.72,
        "investment_required": 8.5,
    },
    "Miami": {
        "base_hosts": 9500,
        "base_guests": 71000,
        "avg_price": 185,
        "growth_rate": 0.11,
        "competition_index": 0.65,
        "investment_required": 6.2,
    },
    "Chicago": {
        "base_hosts": 7200,
        "base_guests": 54000,
        "avg_price": 165,
        "growth_rate": 0.06,
        "competition_index": 0.58,
        "investment_required": 5.8,
    },
    "Austin": {
        "base_hosts": 5800,
        "base_guests": 43000,
        "avg_price": 155,
        "growth_rate": 0.14,
        "competition_index": 0.45,
        "investment_required": 4.1,
    },
    "Nashville": {
        "base_hosts": 6100,
        "base_guests": 47000,
        "avg_price": 162,
        "growth_rate": 0.13,
        "competition_index": 0.48,
        "investment_required": 4.5,
    },
    "Denver": {
        "base_hosts": 5200,
        "base_guests": 39000,
        "avg_price": 158,
        "growth_rate": 0.10,
        "competition_index": 0.52,
        "investment_required": 4.0,
    },
}


def simulate_marketplace_health(n_months=24, seed=42):
    """
    Simulate monthly marketplace health metrics across 24 months.
    Returns DataFrame: month, hosts, guests, bookings, revenue,
    liquidity_ratio, fill_rate, match_rate, utilization,
    take_rate, avg_price, host_churn, guest_retention
    Calibration: two-sided platform dynamics with seasonal variation.
    """
    rng = np.random.default_rng(seed)
    rows = []
    hosts = 10000
    guests = 70000
    for m in range(1, n_months + 1):
        seasonal = 1 + 0.20 * np.sin(2 * np.pi * m / 12 - np.pi / 2)
        host_growth = rng.normal(0.015, 0.005)
        guest_growth = rng.normal(0.022, 0.007)
        host_churn = rng.uniform(0.02, 0.04)
        hosts = int(hosts * (1 + host_growth - host_churn))
        guests = int(guests * (1 + guest_growth))
        liquidity = guests / max(hosts, 1)
        fill_rate = min(0.95, 0.55 + 0.008 * liquidity) * seasonal
        bookings = int(hosts * fill_rate * seasonal * rng.uniform(0.9, 1.1))
        avg_price = rng.normal(185, 15) * seasonal
        take_rate = rng.uniform(0.13, 0.16)
        revenue = bookings * avg_price * take_rate
        rows.append(
            {
                "month": m,
                "hosts": hosts,
                "guests": guests,
                "bookings": bookings,
                "revenue": round(revenue, 0),
                "liquidity_ratio": round(liquidity, 2),
                "fill_rate": round(fill_rate, 3),
                "match_rate": round(min(0.92, fill_rate * 1.05), 3),
                "utilization": round(fill_rate * 0.85, 3),
                "take_rate": round(take_rate, 3),
                "avg_price": round(avg_price, 2),
                "host_churn": round(host_churn, 3),
                "guest_retention": round(rng.uniform(0.62, 0.78), 3),
            }
        )
    return pd.DataFrame(rows)


def simulate_price_elasticity(price_range=(50, 500), true_elasticity=-1.4, seed=42):
    """
    Simulate demand response to price changes.
    Model: ln(Q) = alpha + beta * ln(P) + noise
    Returns DataFrame: price, demand_index, log_price, log_demand,
    revenue, elasticity_local
    Calibration: elasticity -1.4 consistent with academic travel demand literature.
    """
    rng = np.random.default_rng(seed)
    prices = np.linspace(price_range[0], price_range[1], 100)
    alpha = np.log(1000)
    log_q = alpha + true_elasticity * np.log(prices) + rng.normal(0, 0.05, 100)
    demand = np.exp(log_q)
    revenue = prices * demand
    local_elasticity = np.gradient(np.log(demand)) / np.gradient(np.log(prices))
    return pd.DataFrame(
        {
            "price": prices,
            "demand_index": demand,
            "log_price": np.log(prices),
            "log_demand": log_q,
            "revenue": revenue,
            "elasticity_local": local_elasticity,
        }
    )


def find_revenue_maximizing_price(elasticity=-1.4, base_price=185):
    """
    Find price that maximises revenue given demand elasticity.
    For constant elasticity: optimal P* = P * elasticity / (1 + elasticity)
    Returns dict: optimal_price, max_revenue_index,
    current_revenue_index, revenue_gain_pct
    """
    if elasticity <= -1:
        optimal = base_price * abs(elasticity) / (abs(elasticity) - 1)
    else:
        optimal = base_price * 1.5
    current_demand = np.exp(np.log(1000) + elasticity * np.log(base_price))
    optimal_demand = np.exp(np.log(1000) + elasticity * np.log(optimal))
    current_rev = base_price * current_demand
    optimal_rev = optimal * optimal_demand
    return {
        "optimal_price": round(optimal, 2),
        "current_price": base_price,
        "revenue_gain_pct": round((optimal_rev / current_rev - 1) * 100, 1),
        "current_revenue_index": round(current_rev, 0),
        "max_revenue_index": round(optimal_rev, 0),
        "elasticity": elasticity,
    }


def simulate_clv_cohorts(n_cohorts=12, seed=42):
    """
    Simulate guest cohort CLV analysis over 24 months.
    CLV = ARPU * Margin / Churn
    Returns DataFrame: cohort_month, month_since_acquisition,
    retention_rate, arpu, margin, clv, cumulative_revenue
    Calibration: retention curve based on SaaS/marketplace benchmarks.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cohort in range(1, n_cohorts + 1):
        arpu = rng.normal(185, 25)
        margin = rng.uniform(0.13, 0.17)
        monthly_churn = rng.uniform(0.05, 0.12)
        clv = (arpu * margin) / monthly_churn
        retention = 1.0
        cum_rev = 0
        for m in range(0, 25):
            if m > 0:
                retention *= 1 - monthly_churn * (1 + rng.normal(0, 0.01))
            monthly_rev = arpu * margin * retention
            cum_rev += monthly_rev
            rows.append(
                {
                    "cohort_month": cohort,
                    "month_since_acquisition": m,
                    "retention_rate": round(max(0, retention), 4),
                    "arpu": round(arpu, 2),
                    "margin": round(margin, 4),
                    "monthly_churn": round(monthly_churn, 4),
                    "clv": round(clv, 2),
                    "monthly_revenue": round(monthly_rev, 2),
                    "cumulative_revenue": round(cum_rev, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_clv(arpu, margin, churn):
    """Simple CLV formula. Returns float."""
    return round((arpu * margin) / max(churn, 0.001), 2)


def simulate_market_expansion(budget_millions=50.0, seed=42):
    """
    Evaluate ROI of expanding into each market given a budget.
    Returns DataFrame: market, projected_hosts, projected_guests,
    projected_bookings, projected_revenue, investment_required,
    roi_3yr, payback_months, recommendation, score
    Calibration: ROI model based on typical marketplace expansion economics.
    """
    _ = budget_millions, seed
    rows = []
    for market, params in MARKETS.items():
        hosts = int(params["base_hosts"] * (1 + params["growth_rate"]))
        guests = int(params["base_guests"] * (1 + params["growth_rate"]))
        bookings = int(hosts * 0.60 * (1 + params["growth_rate"]))
        revenue = bookings * params["avg_price"] * 0.145
        investment = params["investment_required"]
        roi_3yr = round((revenue * 3 * 0.25 - investment) / investment * 100, 1)
        payback = round(investment / (revenue * 0.25 / 12), 1)
        score = (
            params["growth_rate"] * 40
            + (1 - params["competition_index"]) * 30
            + min(roi_3yr / 100, 1) * 30
        )
        if score > 55:
            rec = "🚀 High Priority"
        elif score > 40:
            rec = "✅ Invest"
        elif score > 25:
            rec = "⏳ Monitor"
        else:
            rec = "❌ Hold"
        rows.append(
            {
                "market": market,
                "projected_hosts": hosts,
                "projected_guests": guests,
                "projected_bookings": bookings,
                "projected_revenue": round(revenue, 0),
                "investment_required_m": investment,
                "growth_rate_pct": round(params["growth_rate"] * 100, 1),
                "competition_index": params["competition_index"],
                "roi_3yr_pct": roi_3yr,
                "payback_months": payback,
                "opportunity_score": round(score, 1),
                "recommendation": rec,
            }
        )
    return pd.DataFrame(rows).sort_values("opportunity_score", ascending=False)


def run_monte_carlo(n_sims=10000, base_bookings=50000, base_price=185, take_rate=0.145, seed=42):
    """
    Monte Carlo simulation of annual platform revenue across n_sims scenarios.
    Parameters drawn from calibrated distributions:
    - Booking growth: Normal(8%, 4%)
    - Price variation: Normal(base, 15%)
    - Take rate: Normal(14.5%, 1%)
    - Seasonal factor: Uniform(0.85, 1.15)
    Returns DataFrame: sim_id, annual_bookings, avg_price,
    take_rate, annual_revenue, booking_growth_rate
    """
    rng = np.random.default_rng(seed)
    growth = rng.normal(0.08, 0.04, n_sims)
    prices = rng.normal(base_price, 15, n_sims)
    rates = rng.normal(take_rate, 0.01, n_sims)
    seasonal = rng.uniform(0.85, 1.15, n_sims)
    bookings = base_bookings * (1 + growth) * seasonal
    revenue = bookings * np.maximum(prices, 50) * np.clip(rates, 0.10, 0.20)
    return pd.DataFrame(
        {
            "sim_id": range(n_sims),
            "annual_bookings": np.round(bookings).astype(int),
            "avg_price": np.round(prices, 2),
            "take_rate": np.round(rates, 4),
            "annual_revenue": np.round(revenue, 0),
            "booking_growth_rate": np.round(growth * 100, 2),
        }
    )


def compute_dynamic_pricing(base_price=185, n_days=365, seed=42):
    """
    Simulate dynamic pricing across 365 days with demand shocks.
    Events: holidays, local events, seasonality.
    Returns DataFrame: day, base_price, demand_index,
    optimal_price, revenue_index, event_type, season
    """
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    seasonal = 1 + 0.25 * np.sin(2 * np.pi * days / 365 - np.pi / 2)
    event_boost = np.ones(n_days)
    event_days = rng.choice(n_days, 20, replace=False)
    event_boost[event_days] = rng.uniform(1.3, 2.5, 20)
    event_types = ["Normal"] * n_days
    for d in event_days:
        event_types[d] = rng.choice(["Holiday", "Concert", "Sports", "Festival"])
    demand = seasonal * event_boost * rng.uniform(0.9, 1.1, n_days)
    optimal_price = base_price * demand**0.6
    revenue = optimal_price * demand
    seasons = []
    for d in days:
        month = ((d - 1) // 30) % 12 + 1
        if month in [12, 1, 2]:
            seasons.append("Winter")
        elif month in [3, 4, 5]:
            seasons.append("Spring")
        elif month in [6, 7, 8]:
            seasons.append("Summer")
        else:
            seasons.append("Fall")
    return pd.DataFrame(
        {
            "day": days,
            "base_price": base_price,
            "demand_index": np.round(demand, 3),
            "optimal_price": np.round(optimal_price, 2),
            "revenue_index": np.round(revenue, 2),
            "event_type": event_types,
            "season": seasons,
        }
    )


def generate_executive_recommendations(health_df, mc_df, expansion_df, elasticity_result, clv_df):
    """
    Auto-generate strategic recommendations based on model outputs.
    Returns list of dicts: {priority, area, finding, recommendation, impact}
    """
    recs = []
    latest = health_df.iloc[-1]
    if latest["fill_rate"] < 0.60:
        recs.append(
            {
                "priority": "🔴 High",
                "area": "Supply-Demand Balance",
                "finding": f"Fill rate at {latest['fill_rate']:.1%} — below 60% threshold",
                "recommendation": "Accelerate host acquisition in undersupplied markets",
                "impact": "Estimated +8–12% revenue uplift",
                "effort": 0.65,
                "revenue_impact": 0.85,
            }
        )
    if latest["liquidity_ratio"] < 6:
        recs.append(
            {
                "priority": "🔴 High",
                "area": "Market Liquidity",
                "finding": f"Liquidity ratio {latest['liquidity_ratio']:.1f}x — below healthy threshold of 6x",
                "recommendation": "Prioritise guest acquisition through targeted promotions",
                "impact": "Estimated +5–9% booking conversion",
                "effort": 0.55,
                "revenue_impact": 0.75,
            }
        )
    rev_opt = elasticity_result
    if rev_opt["revenue_gain_pct"] > 5:
        recs.append(
            {
                "priority": "🟡 Medium",
                "area": "Pricing Strategy",
                "finding": f"Current pricing {rev_opt['revenue_gain_pct']}% below revenue-optimal level",
                "recommendation": f"Test price increase to ${rev_opt['optimal_price']:.0f} in low-competition markets",
                "impact": f"+{rev_opt['revenue_gain_pct']}% revenue without volume loss",
                "effort": 0.35,
                "revenue_impact": 0.60,
            }
        )
    top_market = expansion_df.iloc[0]
    recs.append(
        {
            "priority": "🟡 Medium",
            "area": "Market Expansion",
            "finding": f"{top_market['market']} shows highest opportunity score ({top_market['opportunity_score']:.0f}/100)",
            "recommendation": f"Prioritise ${top_market['investment_required_m']}M investment in {top_market['market']}",
            "impact": f"Projected {top_market['roi_3yr_pct']}% 3-year ROI",
            "effort": 0.80,
            "revenue_impact": 0.70,
        }
    )
    avg_churn = clv_df["monthly_churn"].mean()
    if avg_churn > 0.08:
        recs.append(
            {
                "priority": "🟡 Medium",
                "area": "Guest Retention",
                "finding": f"Average monthly churn {avg_churn:.1%} — reducing to 6% would increase CLV by ~25%",
                "recommendation": "Launch loyalty programme targeting guests after 3rd booking",
                "impact": "Estimated +$22–35 CLV per guest",
                "effort": 0.50,
                "revenue_impact": 0.55,
            }
        )
    p10 = mc_df["annual_revenue"].quantile(0.10)
    p90 = mc_df["annual_revenue"].quantile(0.90)
    recs.append(
        {
            "priority": "🟢 Low",
            "area": "Revenue Risk",
            "finding": f"P10–P90 revenue range: ${p10 / 1e6:.1f}M – ${p90 / 1e6:.1f}M",
            "recommendation": "Maintain 3-month operating reserve to cover P10 downside scenario",
            "impact": "Reduces financial risk from demand shocks",
            "effort": 0.25,
            "revenue_impact": 0.30,
        }
    )
    return recs


def price_sensitivity_table(base_price=185, elasticity=-1.4):
    """Bookings and revenue at price perturbations."""
    rows = []
    for label, pct in [("Current", 0), ("−20%", -0.20), ("−10%", -0.10), ("+10%", 0.10), ("+20%", 0.20)]:
        p = base_price * (1 + pct)
        q = np.exp(np.log(1000) + elasticity * np.log(p))
        rows.append(
            {
                "Scenario": label,
                "Price ($)": round(p, 0),
                "Demand Index": round(q, 0),
                "Revenue Index": round(p * q, 0),
                "vs Current (%)": round(pct * 100, 0) if label != "Current" else 0,
            }
        )
    return pd.DataFrame(rows)


def compute_supply_demand_investment(health_df, budget_m=50.0):
    """ROI comparison for host vs guest acquisition spend."""
    latest = health_df.iloc[-1]
    liquidity = float(latest["liquidity_ratio"])
    fill_rate = float(latest["fill_rate"])

    host_marginal_roi = round(0.14 + max(0, 0.65 - fill_rate) * 0.25, 3)
    guest_marginal_roi = round(0.12 + max(0, 7.0 - liquidity) * 0.04, 3)

    if fill_rate < 0.62 and liquidity >= 6:
        recommendation = "Prioritise **host acquisition** — supply-constrained marketplace with adequate guest demand."
        split = {"hosts_pct": 70, "guests_pct": 30}
    elif liquidity < 6.5 and fill_rate >= 0.58:
        recommendation = "Prioritise **guest acquisition** — demand-side investment needed to improve liquidity."
        split = {"hosts_pct": 30, "guests_pct": 70}
    else:
        recommendation = "Balanced **50/50 split** — marketplace is near equilibrium; test incrementality by side."
        split = {"hosts_pct": 50, "guests_pct": 50}

    return {
        "liquidity_ratio": liquidity,
        "fill_rate": fill_rate,
        "host_roi_per_dollar": host_marginal_roi,
        "guest_roi_per_dollar": guest_marginal_roi,
        "budget_m": budget_m,
        "host_allocation_m": round(budget_m * split["hosts_pct"] / 100, 1),
        "guest_allocation_m": round(budget_m * split["guests_pct"] / 100, 1),
        "recommendation": recommendation,
        "split": split,
    }


def allocate_expansion_budget(expansion_df, budget_m):
    """Waterfall allocation of budget across ranked markets."""
    remaining = budget_m
    rows = []
    for _, row in expansion_df.iterrows():
        inv = row["investment_required_m"]
        if remaining >= inv:
            allocated = inv
            remaining -= inv
            status = "Funded"
        else:
            allocated = 0
            status = "Unfunded"
        rows.append(
            {
                "market": row["market"],
                "investment_required_m": inv,
                "allocated_m": allocated,
                "status": status,
            }
        )
    return pd.DataFrame(rows), remaining
