"""
Marketplace Economics & Supply-Demand Optimization Engine — Streamlit dashboard.
Author: Sherriff Abdul-Hamid | poverty360.org
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from model import (
    MARKETS,
    allocate_expansion_budget,
    compute_clv,
    compute_dynamic_pricing,
    compute_supply_demand_investment,
    find_revenue_maximizing_price,
    generate_executive_recommendations,
    price_sensitivity_table,
    run_monte_carlo,
    simulate_clv_cohorts,
    simulate_market_expansion,
    simulate_marketplace_health,
    simulate_price_elasticity,
)

NAVY = "#1F3864"
NAVY_MID = "#2A4A7F"
GOLD = "#C9A84C"
INK = "#1A1A2E"
BODY = "#2C3E50"
MUTED = "#6B7280"
RULE = "#E2E6EC"
OFF_WHITE = "#F4F6FA"
CARD_SHADOW = "0 2px 8px rgba(0,0,0,0.08)"

st.set_page_config(
    page_title="Marketplace Economics Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@300;400;600;700&display=swap');
  html, body, [class*="css"] {{ font-family: 'Source Sans 3', sans-serif; background: {OFF_WHITE}; }}
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY_MID} 100%); }}
  [data-testid="stSidebar"] * {{ color: #D8E2F0 !important; }}
  [data-testid="stSidebar"] .stSlider label {{ color: #E8EEF8 !important; font-weight: 600 !important; }}
  .hero-wrap {{
    background: linear-gradient(135deg, {NAVY} 0%, {NAVY_MID} 65%, #2E5490 100%);
    border-left: 6px solid {GOLD}; border-radius: 8px; padding: 28px 36px 24px;
    margin-bottom: 20px; box-shadow: {CARD_SHADOW};
  }}
  .hero-eye {{ font-size: 11px; font-weight: 700; letter-spacing: 2.5px; color: {GOLD};
               text-transform: uppercase; margin-bottom: 8px; }}
  .hero-title {{ font-size: 26px; font-weight: 700; color: #FFFFFF; line-height: 1.3; margin-bottom: 8px; }}
  .hero-sub {{ font-size: 13.5px; color: #B0BFD8; line-height: 1.65; max-width: 960px; }}
  .kpi-card {{
    background: #FFFFFF; border: 1px solid {RULE}; border-top: 3px solid {NAVY};
    border-radius: 8px; padding: 16px 18px; text-align: center;
    box-shadow: {CARD_SHADOW}; min-height: 96px;
  }}
  .kpi-value {{ font-size: 1.55rem; font-weight: 700; color: {NAVY}; margin: 0; line-height: 1.15; }}
  .kpi-label {{ font-size: 10px; font-weight: 700; color: {MUTED}; margin: 8px 0 0;
                text-transform: uppercase; letter-spacing: 1px; }}
  .kpi-value-lg {{ font-size: 2.2rem; font-weight: 700; color: {NAVY}; text-align: center;
                   padding: 20px; background: #FFFFFF; border-radius: 8px;
                   box-shadow: {CARD_SHADOW}; border-top: 3px solid {GOLD}; }}
  .insight-box {{
    background: #FFFFFF; border-left: 4px solid {NAVY}; border-radius: 6px;
    padding: 14px 18px; font-size: 13px; color: {BODY}; line-height: 1.65;
    margin: 12px 0 18px; box-shadow: {CARD_SHADOW};
  }}
  .insight-label {{ font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
                    color: {GOLD}; text-transform: uppercase; margin-bottom: 6px; }}
  .section-header {{
    font-size: 11px; font-weight: 700; color: {NAVY}; letter-spacing: 1.5px;
    text-transform: uppercase; border-bottom: 2px solid {GOLD};
    padding-bottom: 6px; margin-bottom: 14px; margin-top: 8px;
  }}
  .rec-card {{
    background: #FFFFFF; border: 1px solid {RULE}; border-radius: 10px;
    padding: 18px 20px; margin-bottom: 14px; box-shadow: {CARD_SHADOW};
    position: relative;
  }}
  .rec-priority {{ position: absolute; top: 14px; right: 16px; font-size: 0.85rem; font-weight: 700; }}
  .rec-area {{ font-size: 0.72rem; font-weight: 700; color: {NAVY}; text-transform: uppercase;
               letter-spacing: 1px; margin-bottom: 6px; }}
  button[data-baseweb="tab"] {{ font-weight: 600 !important; color: {NAVY} !important; }}
</style>
""",
    unsafe_allow_html=True,
)

st.info(
    "📊 **Data Notice:** All data is fully synthetic, generated from "
    "calibrated economic and marketplace models in `model.py`. "
    "No real user data, proprietary business data, or scraped data is used. "
    "Parameters are calibrated to published marketplace research and "
    "industry benchmarks. See README for details.",
    icon=None,
)


def kpi_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.markdown(
            f'<div class="kpi-card"><p class="kpi-value">{value}</p><p class="kpi-label">{label}</p></div>',
            unsafe_allow_html=True,
        )


def insight_box(text: str) -> None:
    st.markdown(
        f'<div class="insight-box"><div class="insight-label">Key Insight</div>{text}</div>',
        unsafe_allow_html=True,
    )


def gauge_color(pct: float) -> str:
    if pct >= 0.70:
        return "#1A7A2E"
    if pct >= 0.50:
        return "#B8560A"
    return "#C8382A"


@st.cache_data
def load_health(months: int) -> pd.DataFrame:
    return simulate_marketplace_health(n_months=months)


@st.cache_data
def load_elasticity(true_elasticity: float = -1.4) -> pd.DataFrame:
    return simulate_price_elasticity(true_elasticity=true_elasticity)


@st.cache_data
def load_clv() -> pd.DataFrame:
    return simulate_clv_cohorts()


@st.cache_data
def load_expansion() -> pd.DataFrame:
    return simulate_market_expansion()


@st.cache_data
def load_mc(n_sims: int, base_price: float, take_rate: float) -> pd.DataFrame:
    return run_monte_carlo(n_sims=n_sims, base_price=base_price, take_rate=take_rate)


@st.cache_data
def load_pricing(base_price: float) -> pd.DataFrame:
    return compute_dynamic_pricing(base_price=base_price)


with st.sidebar:
    st.markdown("### 📈 Economics Engine")
    st.markdown("**Marketplace Supply-Demand Optimization**")
    st.markdown("---")
    st.markdown("**Global Parameters**")
    base_price = st.slider("Base Listing Price ($)", 80, 400, 185)
    take_rate = st.slider("Platform Take Rate (%)", 10, 22, 14) / 100
    n_months = st.slider("Forecast Horizon (months)", 12, 36, 24)
    st.markdown("---")
    st.caption(
        "Built by [Sherriff Abdul-Hamid](https://poverty360.org)  \n"
        "github.com/S-ABDUL-AI  \n\n"
        "**Data:** All data is fully synthetic, generated from calibrated "
        "economic models and marketplace parameters. No real user, proprietary, "
        "or scraped data is used. See README and model.py for full transparency."
    )

health_df = load_health(n_months)
clv_df = load_clv()
expansion_df = load_expansion()
pricing_df = load_pricing(base_price)

st.markdown(
    """
<div class="hero-wrap">
  <div class="hero-eye">Portfolio · Marketplace Economics</div>
  <div class="hero-title">Marketplace Economics &amp; Supply-Demand Optimization Engine</div>
  <div class="hero-sub">
    Strategic decision-support for two-sided marketplace economics — supply-demand health,
    price elasticity, CLV, market expansion ROI, Monte Carlo forecasting, and executive recommendations.
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Marketplace Health",
        "Price Elasticity",
        "CLV & Retention",
        "Market Expansion",
        "Monte Carlo Forecast",
        "Executive Recommendations",
    ]
)

# ── TAB 1: MARKETPLACE HEALTH ─────────────────────────────────────────────────
with tab1:
    latest = health_df.iloc[-1]
    kpi_row(
        [
            ("Current Hosts", f"{latest['hosts']:,}"),
            ("Current Guests", f"{latest['guests']:,}"),
            ("Liquidity Ratio", f"{latest['liquidity_ratio']:.1f}x"),
            ("Fill Rate", f"{latest['fill_rate']:.1%}"),
            ("Monthly Revenue", f"${latest['revenue']:,.0f}"),
        ]
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Supply &amp; Demand Growth</div>', unsafe_allow_html=True)
        supply_df = health_df.melt(
            id_vars=["month"], value_vars=["hosts", "guests"], var_name="Metric", value_name="Count"
        )
        fig_supply = px.line(
            supply_df,
            x="month",
            y="Count",
            color="Metric",
            color_discrete_map={"hosts": NAVY, "guests": GOLD},
        )
        fig_supply.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_supply, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Revenue Trend</div>', unsafe_allow_html=True)
        rev_df = health_df.copy()
        rev_df["rolling_3m"] = rev_df["revenue"].rolling(3, min_periods=1).mean()
        fig_rev = go.Figure()
        fig_rev.add_trace(
            go.Scatter(x=rev_df["month"], y=rev_df["revenue"], name="Monthly Revenue", line=dict(color=NAVY))
        )
        fig_rev.add_trace(
            go.Scatter(
                x=rev_df["month"],
                y=rev_df["rolling_3m"],
                name="3-Month Rolling Avg",
                line=dict(color=GOLD, dash="dash"),
            )
        )
        fig_rev.update_layout(template="plotly_white", height=360, yaxis_title="Revenue ($)")
        st.plotly_chart(fig_rev, use_container_width=True)

    g1, g2, g3 = st.columns(3)
    for col, metric, title in zip(
        [g1, g2, g3],
        [("fill_rate", "Fill Rate"), ("liquidity_ratio", "Liquidity Ratio"), ("guest_retention", "Guest Retention")],
        ["Fill Rate", "Liquidity Ratio", "Guest Retention"],
    ):
        val = float(latest[metric[0]])
        display_pct = val if metric[0] != "liquidity_ratio" else min(val / 10, 1.0)
        with col:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=val * 100 if metric[0] != "liquidity_ratio" else val,
                    number={"suffix": "%" if metric[0] != "liquidity_ratio" else "x"},
                    title={"text": title},
                    gauge={
                        "axis": {"range": [0, 100 if metric[0] != "liquidity_ratio" else 12]},
                        "bar": {"color": gauge_color(display_pct)},
                        "threshold": {"line": {"color": "#C8382A", "width": 3}, "value": 50},
                    },
                )
            )
            fig_g.update_layout(height=260, margin=dict(t=40, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

    st.markdown('<div class="section-header">Health Metrics Heatmap</div>', unsafe_allow_html=True)
    heat_metrics = ["fill_rate", "liquidity_ratio", "match_rate", "utilization", "guest_retention", "host_churn"]
    heat_df = health_df.set_index("month")[heat_metrics].T
    fig_heat = px.imshow(
        heat_df.values,
        x=heat_df.columns.astype(str),
        y=heat_metrics,
        color_continuous_scale=[[0, "#E8EEF8"], [0.5, NAVY_MID], [1, NAVY]],
        aspect="auto",
    )
    fig_heat.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_heat, use_container_width=True)

    if latest["fill_rate"] < 0.60:
        action = "Accelerate host supply — fill rate is below the 60% health threshold."
    elif latest["liquidity_ratio"] < 6:
        action = "Invest in guest acquisition — liquidity ratio is below the 6x benchmark."
    else:
        action = "Maintain balanced growth — marketplace metrics are within healthy ranges."
    insight_box(
        f"Marketplace health summary: <strong>{latest['hosts']:,}</strong> hosts serving "
        f"<strong>{latest['guests']:,}</strong> guests at <strong>{latest['fill_rate']:.1%}</strong> fill rate "
        f"and <strong>{latest['liquidity_ratio']:.1f}x</strong> liquidity. "
        f"Top priority action: {action}"
    )

# ── TAB 2: PRICE ELASTICITY ───────────────────────────────────────────────────
with tab2:
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        elasticity_input = st.slider("Demand Elasticity", -3.0, -0.3, -1.4, 0.1)
    with col_c2:
        price_input = st.slider("Current Price ($)", 80, 400, base_price)

    elasticity_df = load_elasticity(elasticity_input)
    rev_opt = find_revenue_maximizing_price(elasticity=elasticity_input, base_price=price_input)
    elastic_label = "elastic" if abs(elasticity_input) > 1 else "inelastic"

    kpi_row(
        [
            ("Estimated Elasticity", f"{elasticity_input:.1f}"),
            ("Revenue-Optimal Price", f"${rev_opt['optimal_price']:.0f}"),
            ("Revenue Gain (Optimal)", f"+{rev_opt['revenue_gain_pct']:.1f}%"),
            ("Current vs Optimal Rev.", f"${rev_opt['current_revenue_index']:,.0f} → ${rev_opt['max_revenue_index']:,.0f}"),
        ]
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Demand Curve (Log-Log)</div>', unsafe_allow_html=True)
        fig_dem = px.scatter(elasticity_df, x="log_price", y="log_demand", opacity=0.6, color_discrete_sequence=[NAVY])
        x_fit = np.linspace(elasticity_df["log_price"].min(), elasticity_df["log_price"].max(), 50)
        y_fit = np.log(1000) + elasticity_input * x_fit
        fig_dem.add_trace(go.Scatter(x=x_fit, y=y_fit, mode="lines", name="Fitted", line=dict(color=GOLD, width=2)))
        fig_dem.update_layout(template="plotly_white", height=360, xaxis_title="ln(Price)", yaxis_title="ln(Demand)")
        st.plotly_chart(fig_dem, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Revenue Curve</div>', unsafe_allow_html=True)
        fig_rev_c = px.line(elasticity_df, x="price", y="revenue", color_discrete_sequence=[NAVY])
        fig_rev_c.add_vline(x=rev_opt["optimal_price"], line_dash="dash", line_color=GOLD, annotation_text="Optimal")
        fig_rev_c.add_vline(x=price_input, line_dash="dot", line_color=MUTED, annotation_text="Current")
        fig_rev_c.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_rev_c, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Elastic vs Inelastic Regions</div>', unsafe_allow_html=True)
        regions = pd.DataFrame(
            {
                "Region": ["Elastic (|ε| > 1)", "Inelastic (|ε| < 1)"],
                "Interpretation Score": [abs(elasticity_input) if abs(elasticity_input) > 1 else 0,
                                       1 if abs(elasticity_input) < 1 else 0],
            }
        )
        fig_reg = px.bar(
            regions,
            x="Region",
            y="Interpretation Score",
            color="Region",
            color_discrete_map={"Elastic (|ε| > 1)": NAVY, "Inelastic (|ε| < 1)": MUTED},
        )
        fig_reg.update_layout(template="plotly_white", showlegend=False, height=320)
        st.plotly_chart(fig_reg, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Price Sensitivity Table</div>', unsafe_allow_html=True)
        sens = price_sensitivity_table(price_input, elasticity_input)
        st.dataframe(sens, use_container_width=True, hide_index=True)

    st.latex(r"\ln(Q) = \alpha + \beta \ln(P) + \varepsilon")
    st.latex(
        r"P^* = \frac{\hat{\beta}}{\hat{\beta} + 1} \cdot P_0 \quad \text{(Revenue-maximising price)}"
    )

    insight_box(
        f"Demand is <strong>{elastic_label}</strong> (ε = {elasticity_input:.1f}). "
        f"{'A 1% price increase reduces quantity by more than 1% — use caution with price hikes.' if elastic_label == 'elastic' else 'Quantity is relatively insensitive to price — there may be room to increase prices.'} "
        f"Revenue-optimal price is <strong>${rev_opt['optimal_price']:.0f}</strong>, "
        f"representing a potential <strong>+{rev_opt['revenue_gain_pct']:.1f}%</strong> revenue uplift vs current pricing."
    )

# ── TAB 3: CLV & RETENTION ────────────────────────────────────────────────────
with tab3:
    cohort_summary = clv_df.groupby("cohort_month").first().reset_index()
    avg_clv = cohort_summary["clv"].mean()
    avg_churn = cohort_summary["monthly_churn"].mean()
    ret_12 = clv_df[clv_df["month_since_acquisition"] == 12]["retention_rate"].mean()

    kpi_row(
        [
            ("Average CLV", f"${avg_clv:,.0f}"),
            ("Average Monthly Churn", f"{avg_churn:.1%}"),
            ("12-Month Retention", f"{ret_12:.1%}"),
            ("Revenue per Cohort", f"${cohort_summary['cumulative_revenue'].iloc[-1]:,.0f}"),
        ]
    )

    st.markdown('<div class="section-header">Interactive CLV Calculator</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    arpu_input = col1.slider("ARPU ($/month)", 50, 500, 185)
    margin_input = col2.slider("Contribution Margin (%)", 5, 30, 14) / 100
    churn_input = col3.slider("Monthly Churn Rate (%)", 1, 20, 8) / 100
    clv_calc = compute_clv(arpu_input, margin_input, churn_input)
    st.markdown(f'<div class="kpi-value-lg">Estimated CLV: ${clv_calc:,.2f}</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Cohort Retention Curves</div>', unsafe_allow_html=True)
        fig_ret = px.line(
            clv_df,
            x="month_since_acquisition",
            y="retention_rate",
            color="cohort_month",
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig_ret.update_layout(template="plotly_white", height=360, yaxis_tickformat=".0%")
        st.plotly_chart(fig_ret, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">CLV Distribution</div>', unsafe_allow_html=True)
        fig_clv = px.histogram(cohort_summary, x="clv", nbins=20, color_discrete_sequence=[NAVY])
        fig_clv.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_clv, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown('<div class="section-header">Cumulative Revenue by Cohort</div>', unsafe_allow_html=True)
        fig_cum = px.area(
            clv_df,
            x="month_since_acquisition",
            y="cumulative_revenue",
            color="cohort_month",
            color_discrete_sequence=px.colors.sequential.Blues_r,
        )
        fig_cum.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_cum, use_container_width=True)

    with col_d:
        st.markdown('<div class="section-header">CLV Sensitivity (ARPU × Churn)</div>', unsafe_allow_html=True)
        arpu_grid = np.linspace(100, 300, 15)
        churn_grid = np.linspace(0.04, 0.15, 15)
        heat_clv = np.array([[compute_clv(a, 0.14, c) for c in churn_grid] for a in arpu_grid])
        fig_clv_h = px.imshow(
            heat_clv,
            x=[f"{c:.0%}" for c in churn_grid],
            y=[f"${a:.0f}" for a in arpu_grid],
            color_continuous_scale=[[0, "#E8EEF8"], [1, NAVY]],
            labels=dict(x="Monthly Churn", y="ARPU", color="CLV"),
        )
        fig_clv_h.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_clv_h, use_container_width=True)

    st.latex(r"CLV = \frac{ARPU \times Margin}{Monthly\ Churn\ Rate}")

    churn_delta_clv = compute_clv(arpu_input, margin_input, churn_input) - compute_clv(
        arpu_input, margin_input, churn_input + 0.01
    )
    insight_box(
        f"Each <strong>1 percentage point</strong> reduction in monthly churn is worth approximately "
        f"<strong>${abs(churn_delta_clv):,.0f}</strong> in CLV at current ARPU and margin assumptions. "
        f"Average cohort CLV is <strong>${avg_clv:,.0f}</strong> with <strong>{avg_churn:.1%}</strong> monthly churn."
    )

# ── TAB 4: MARKET EXPANSION ───────────────────────────────────────────────────
with tab4:
    st.markdown(
        """
<div style='background:#1F3864; color:white; border-radius:10px;
     padding:20px; margin-bottom:20px; text-align:center;'>
  <div style='font-size:1.3rem; font-weight:700;'>💼 Executive Question</div>
  <div style='font-size:1.0rem; margin-top:8px; color:#CFD8DC;'>
    Given $50M, which market should Airbnb prioritise for expansion?
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    budget = st.slider("Available Investment Budget ($M)", 5.0, 100.0, 50.0, 2.5)
    alloc_df, remaining = allocate_expansion_budget(expansion_df, budget)
    funded = alloc_df[alloc_df["allocated_m"] > 0]
    top = expansion_df.iloc[0]
    fundable_count = int((expansion_df["investment_required_m"] <= budget).sum())

    kpi_row(
        [
            ("Top Market", top["market"]),
            ("Best ROI", f"{expansion_df['roi_3yr_pct'].max():.0f}%"),
            ("Fastest Payback", f"{expansion_df['payback_months'].min():.0f} mo"),
            ("Markets Fundable", f"{fundable_count} / {len(expansion_df)}"),
        ]
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Opportunity Score Ranking</div>', unsafe_allow_html=True)
        fig_score = px.bar(
            expansion_df,
            x="opportunity_score",
            y="market",
            orientation="h",
            color="recommendation",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_score.update_layout(template="plotly_white", height=380, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_score, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Growth vs ROI Bubble Chart</div>', unsafe_allow_html=True)
        fig_bub = px.scatter(
            expansion_df,
            x="growth_rate_pct",
            y="roi_3yr_pct",
            size="projected_revenue",
            color="recommendation",
            hover_name="market",
            size_max=40,
        )
        fig_bub.update_layout(template="plotly_white", height=380)
        st.plotly_chart(fig_bub, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Budget Allocation Waterfall</div>', unsafe_allow_html=True)
        wf = funded.copy()
        fig_wf = go.Figure(
            go.Waterfall(
                x=wf["market"].tolist() + ["Remaining"],
                y=wf["allocated_m"].tolist() + [remaining],
                measure=["relative"] * len(wf) + ["total"],
                connector={"line": {"color": MUTED}},
                increasing={"marker": {"color": NAVY}},
                totals={"marker": {"color": GOLD}},
            )
        )
        fig_wf.update_layout(template="plotly_white", height=360, title=f"${budget:.0f}M Budget Allocation")
        st.plotly_chart(fig_wf, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Payback Period Comparison</div>', unsafe_allow_html=True)
        fig_pb = px.bar(
            expansion_df.sort_values("payback_months"),
            x="payback_months",
            y="market",
            orientation="h",
            color_discrete_sequence=[NAVY],
        )
        fig_pb.update_layout(template="plotly_white", height=360, xaxis_title="Months to Payback")
        st.plotly_chart(fig_pb, use_container_width=True)

    st.markdown('<div class="section-header">Market Recommendations</div>', unsafe_allow_html=True)
    st.dataframe(
        expansion_df[
            [
                "market",
                "opportunity_score",
                "roi_3yr_pct",
                "payback_months",
                "investment_required_m",
                "recommendation",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    funded_markets = ", ".join(funded["market"].tolist()) if len(funded) else "None fully fundable"
    insight_box(
        f"With <strong>${budget:.0f}M</strong>, prioritise <strong>{top['market']}</strong> "
        f"(score {top['opportunity_score']:.0f}/100, {top['roi_3yr_pct']:.0f}% 3-yr ROI). "
        f"Fully fundable markets within budget: <strong>{funded_markets}</strong>. "
        f"Remaining unallocated: <strong>${remaining:.1f}M</strong>."
    )

# ── TAB 5: MONTE CARLO ────────────────────────────────────────────────────────
with tab5:
    col_mc1, col_mc2 = st.columns(2)
    with col_mc1:
        n_sims = st.selectbox("Number of Simulations", [1000, 5000, 10000, 50000], index=2)
    with col_mc2:
        confidence = st.slider("Confidence Interval (%)", 80, 99, 90)

    mc_df = load_mc(n_sims, base_price, take_rate)
    p50 = mc_df["annual_revenue"].median()
    p10 = mc_df["annual_revenue"].quantile(0.10)
    p90 = mc_df["annual_revenue"].quantile(0.90)
    lo_q = (100 - confidence) / 200
    hi_q = 1 - lo_q
    p_lo = mc_df["annual_revenue"].quantile(lo_q)
    p_hi = mc_df["annual_revenue"].quantile(hi_q)
    prob_50m = (mc_df["annual_revenue"] > 50_000_000).mean() * 100

    kpi_row(
        [
            ("P50 Annual Revenue", f"${p50 / 1e6:.1f}M"),
            ("P10 (Downside)", f"${p10 / 1e6:.1f}M"),
            ("P90 (Upside)", f"${p90 / 1e6:.1f}M"),
            ("P(Revenue > $50M)", f"{prob_50m:.1f}%"),
        ]
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Revenue Distribution</div>', unsafe_allow_html=True)
        fig_hist = px.histogram(mc_df, x="annual_revenue", nbins=60, color_discrete_sequence=[NAVY])
        for val, label, color in [(p10, "P10", "#C8382A"), (p50, "P50", GOLD), (p90, "P90", "#1A7A2E")]:
            fig_hist.add_vline(x=val, line_dash="dash", line_color=color, annotation_text=label)
        fig_hist.update_layout(template="plotly_white", height=360, xaxis_title="Annual Revenue ($)")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Cumulative Distribution (CDF)</div>', unsafe_allow_html=True)
        sorted_rev = np.sort(mc_df["annual_revenue"])
        cdf_y = np.arange(1, len(sorted_rev) + 1) / len(sorted_rev)
        fig_cdf = go.Figure(go.Scatter(x=sorted_rev, y=cdf_y, line=dict(color=NAVY)))
        fig_cdf.update_layout(template="plotly_white", height=360, yaxis_tickformat=".0%", xaxis_title="Annual Revenue ($)")
        st.plotly_chart(fig_cdf, use_container_width=True)

    st.markdown('<div class="section-header">Variance Drivers (Tornado)</div>', unsafe_allow_html=True)
    tornado_vars = {
        "Booking Growth": mc_df["booking_growth_rate"].std(),
        "Avg Price": mc_df["avg_price"].std(),
        "Take Rate": mc_df["take_rate"].std() * 10000,
    }
    tor_df = pd.DataFrame({"Variable": list(tornado_vars.keys()), "Std Dev Impact": list(tornado_vars.values())})
    tor_df = tor_df.sort_values("Std Dev Impact")
    fig_tor = px.bar(tor_df, x="Std Dev Impact", y="Variable", orientation="h", color_discrete_sequence=[NAVY])
    fig_tor.update_layout(template="plotly_white", height=280)
    st.plotly_chart(fig_tor, use_container_width=True)

    scenarios = pd.DataFrame(
        {
            "Scenario": ["Bear Case (P10)", "Base Case (P50)", "Bull Case (P90)"],
            "Annual Bookings": [
                mc_df.loc[mc_df["annual_revenue"] <= p10, "annual_bookings"].median(),
                mc_df.loc[mc_df["annual_revenue"].between(p50 * 0.98, p50 * 1.02), "annual_bookings"].median(),
                mc_df.loc[mc_df["annual_revenue"] >= p90, "annual_bookings"].median(),
            ],
            "Avg Price ($)": [
                mc_df.loc[mc_df["annual_revenue"] <= p10, "avg_price"].median(),
                mc_df["avg_price"].median(),
                mc_df.loc[mc_df["annual_revenue"] >= p90, "avg_price"].median(),
            ],
            "Take Rate (%)": [
                mc_df.loc[mc_df["annual_revenue"] <= p10, "take_rate"].median() * 100,
                mc_df["take_rate"].median() * 100,
                mc_df.loc[mc_df["annual_revenue"] >= p90, "take_rate"].median() * 100,
            ],
            "Annual Revenue ($M)": [p10 / 1e6, p50 / 1e6, p90 / 1e6],
        }
    )
    st.dataframe(scenarios, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header">Dynamic Pricing Simulation (365 Days)</div>', unsafe_allow_html=True)
    base_rev = (pricing_df["base_price"] * pricing_df["demand_index"]).sum()
    dyn_rev = pricing_df["revenue_index"].sum()
    uplift_pct = (dyn_rev / base_rev - 1) * 100
    peak_mult = pricing_df.loc[pricing_df["event_type"] != "Normal", "demand_index"].max()
    seasonal_spread = pricing_df.groupby("season")["demand_index"].mean().max() - pricing_df.groupby("season")["demand_index"].mean().min()

    col_dp1, col_dp2 = st.columns([2, 1])
    with col_dp1:
        fig_dp = go.Figure()
        fig_dp.add_trace(
            go.Scatter(
                x=pricing_df["day"],
                y=pricing_df["optimal_price"],
                name="Dynamic Price",
                line=dict(color=NAVY, width=1),
            )
        )
        fig_dp.add_trace(
            go.Scatter(
                x=pricing_df["day"],
                y=pricing_df["base_price"],
                name="Base Price",
                line=dict(color=MUTED, dash="dash"),
            )
        )
        event_days = pricing_df[pricing_df["event_type"] != "Normal"]
        fig_dp.add_trace(
            go.Scatter(
                x=event_days["day"],
                y=event_days["optimal_price"],
                mode="markers",
                name="Events",
                marker=dict(color=GOLD, size=6),
            )
        )
        fig_dp.update_layout(template="plotly_white", height=340, xaxis_title="Day", yaxis_title="Price ($)")
        st.plotly_chart(fig_dp, use_container_width=True)

    with col_dp2:
        st.markdown(
            f"""
**Dynamic Pricing Summary**

- Avg revenue uplift: **+{uplift_pct:.1f}%**
- Peak event multiplier: **{peak_mult:.2f}x**
- Seasonal demand spread: **{seasonal_spread:.2f}**
- Event days modelled: **{(pricing_df['event_type'] != 'Normal').sum()}**
"""
        )

    insight_box(
        f"Monte Carlo ({n_sims:,} sims): P50 revenue is <strong>${p50 / 1e6:.1f}M</strong> with "
        f"<strong>{confidence}%</strong> CI of ${p_lo / 1e6:.1f}M – ${p_hi / 1e6:.1f}M. "
        f"Downside P10 (${p10 / 1e6:.1f}M) warrants a 3-month operating reserve. "
        f"Dynamic pricing adds <strong>+{uplift_pct:.1f}%</strong> vs flat pricing."
    )

# ── TAB 6: EXECUTIVE RECOMMENDATIONS ──────────────────────────────────────────
with tab6:
    rev_opt = find_revenue_maximizing_price(elasticity=-1.4, base_price=base_price)
    mc_df_tab6 = load_mc(10000, base_price, take_rate)
    recs = generate_executive_recommendations(health_df, mc_df_tab6, expansion_df, rev_opt, clv_df)

    st.markdown("## 📋 Strategic Recommendations")
    st.markdown("Auto-generated from model outputs across all five analytical modules.")

    for rec in recs:
        st.markdown(
            f"""
<div class="rec-card">
  <div class="rec-priority">{rec['priority']}</div>
  <div class="rec-area">{rec['area']}</div>
  <div style="color:{MUTED}; font-size:0.9rem; margin-bottom:8px;">{rec['finding']}</div>
  <div style="font-weight:700; color:{INK}; margin-bottom:6px;">{rec['recommendation']}</div>
  <div style="color:#1A7A2E; font-size:0.88rem;">Impact: {rec['impact']}</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-header">Prioritisation Matrix (Impact vs Effort)</div>', unsafe_allow_html=True)
    matrix_df = pd.DataFrame(recs)
    fig_matrix = px.scatter(
        matrix_df,
        x="effort",
        y="revenue_impact",
        text="area",
        size=[30] * len(matrix_df),
        color="priority",
        color_discrete_map={"🔴 High": "#C8382A", "🟡 Medium": "#B8560A", "🟢 Low": "#1A7A2E"},
    )
    fig_matrix.update_traces(textposition="top center")
    fig_matrix.add_hline(y=0.5, line_dash="dot", line_color=MUTED)
    fig_matrix.add_vline(x=0.5, line_dash="dot", line_color=MUTED)
    fig_matrix.update_layout(
        template="plotly_white",
        height=420,
        xaxis_title="Implementation Effort →",
        yaxis_title="Revenue Impact →",
        title="McKinsey-Style Prioritisation Matrix",
    )
    st.plotly_chart(fig_matrix, use_container_width=True)

    st.markdown("### 💼 Should Airbnb Invest $50M in Hosts or Guests?")
    invest = compute_supply_demand_investment(health_df, budget_m=50.0)

    col1, col2, col3 = st.columns(3)
    col1.metric("Liquidity Ratio", f"{invest['liquidity_ratio']:.1f}x")
    col2.metric("Host ROI ($1 invested)", f"${invest['host_roi_per_dollar']:.2f} return")
    col3.metric("Guest ROI ($1 invested)", f"${invest['guest_roi_per_dollar']:.2f} return")

    st.markdown(
        f"""
**Current marketplace balance:** Fill rate {invest['fill_rate']:.1%}, liquidity {invest['liquidity_ratio']:.1f}x.

| Side | Allocation | Expected ROI per $1 |
|------|------------|---------------------|
| Host acquisition | ${invest['host_allocation_m']:.0f}M ({invest['split']['hosts_pct']}%) | ${invest['host_roi_per_dollar']:.2f} |
| Guest acquisition | ${invest['guest_allocation_m']:.0f}M ({invest['split']['guests_pct']}%) | ${invest['guest_roi_per_dollar']:.2f} |
"""
    )

    insight_box(
        f"<strong>Recommendation:</strong> {invest['recommendation']} "
        f"At ${invest['budget_m']:.0f}M, allocate <strong>${invest['host_allocation_m']:.0f}M</strong> to hosts and "
        f"<strong>${invest['guest_allocation_m']:.0f}M</strong> to guests based on marginal ROI and current "
        f"supply-demand imbalance."
    )
