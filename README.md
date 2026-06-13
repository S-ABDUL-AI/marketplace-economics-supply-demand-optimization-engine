# 📈 Marketplace Economics & Supply-Demand Optimization Engine

**Strategic decision-support for two-sided marketplace economics**  
Built by Sherriff Abdul-Hamid | [poverty360.org](https://poverty360.org) | [github.com/S-ABDUL-AI](https://github.com/S-ABDUL-AI)

[![Open App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://marketplace-economics-engine.streamlit.app)

## Executive Question

**Should Airbnb spend $50M attracting more hosts or more guests?**

This engine answers that question — and five more like it — using calibrated 
economic models of supply-demand dynamics, price elasticity, customer lifetime 
value, market expansion ROI, and Monte Carlo revenue forecasting.

| Strategic Question | Model | Tab |
|-------------------|-------|-----|
| Is the marketplace healthy? | Supply-demand health metrics | 1 |
| Are we pricing optimally? | Log-log elasticity model | 2 |
| What is a guest worth? | CLV = ARPU × Margin / Churn | 3 |
| Which market should we enter? | Multi-criteria expansion scoring | 4 |
| What is our revenue range? | Monte Carlo (10,000 scenarios) | 5 |
| What should leadership do? | Auto-generated recommendations | 6 |

## Data

All data is **fully synthetic**, generated from calibrated economic models 
in `model.py`. No real user data, proprietary business data, or scraped 
data is used.

**Calibration sources:**
- Price elasticity: Published academic research on accommodation demand 
  elasticity (-0.5 to -2.5 range, Airbnb-specific estimates ~-1.2 to -1.6)
- CLV/churn: SaaS and marketplace platform benchmarks
- Market parameters: Published Airbnb investor materials and city-level 
  accommodation market research
- Monte Carlo parameters: Typical marketplace revenue distribution ranges
- Dynamic pricing: Revenue management literature for short-term rentals

**Why synthetic data?**

Production marketplace data is proprietary and cannot be shared publicly. 
Synthetic data allows full methodological transparency — every assumption 
is explicit in `model.py` and can be inspected, challenged, or modified.

**To use with real data:** Replace simulation functions in `model.py` with 
your own data loaders. The `app.py` pipeline requires no changes if the 
DataFrame schema matches.

## Models

| Model | Formula | Application |
|-------|---------|-------------|
| Price Elasticity | ln(Q) = α + β·ln(P) | Revenue optimisation |
| Customer LTV | CLV = ARPU × Margin / Churn | Retention prioritisation |
| Market Scoring | Weighted growth × competition × ROI | Expansion decisions |
| Monte Carlo | 10,000 scenarios from calibrated distributions | Risk quantification |
| Dynamic Pricing | Demand-weighted price optimisation | Seasonal yield management |

## Target Roles

| Company | Team | Application |
|---------|------|-------------|
| Airbnb | Senior Staff Analytics | Guest app economics and marketplace health |
| Uber/Lyft | Marketplace Science | Driver-rider supply-demand optimisation |
| DoorDash/Instacart | Economics | Restaurant-consumer marketplace dynamics |
| McKinsey/BCG | Analytics | Client marketplace strategy |
| Private Equity | Value creation | Platform business due diligence |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
MARKETPLACE_ECONOMICS_ENGINE/
├── app.py              # Streamlit dashboard (6 tabs)
├── model.py            # Economic simulation and optimisation logic
├── requirements.txt    # Python dependencies
└── README.md
```

## Author

**Sherriff Abdul-Hamid**  
Data Scientist · Applied Economist · Marketplace Analytics  

[poverty360.org](https://poverty360.org) | [LinkedIn](https://www.linkedin.com/in/abdul-hamid-sherriff-08583354/) | [GitHub](https://github.com/S-ABDUL-AI)
