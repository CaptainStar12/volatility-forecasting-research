# volatility-forecasting-research
# Volatility Forecasting and Signal Testing on ETFs

Out-of-sample research on daily ETF data (1993–2026). The main finding: **volatility is forecastable, and sizing positions by forecast volatility cut maximum drawdown by roughly 50–60% on four of five ETFs.** Eight candidate return-prediction signals were pre-registered and tested; none passed.

All tests use a fixed split (train before 2015-01-01, test 2015–2026), a one-day execution delay, and trading costs. Rules were written before results were seen, and every result is reported, including the failures.

## Contents

| File | What it does |
|---|---|
| `har_volatility_backtest.py` | HAR volatility models, forecast comparisons (Diebold-Mariano), volatility-targeting and momentum backtests |
| `signal_tests.py` | Kalman-filter spread tests (GLD vs SLV), information-coefficient screen, phase-coherence and mutual-information signals |

## Data and setup

- Daily adjusted OHLCV from [Tiingo](https://www.tiingo.com/) for SPY, QQQ, IWM, TLT, GLD and SLV, cached locally as CSV (not included in this repo).
- Python: `pip install pandas numpy statsmodels scipy tiingo`
- To download data, set an API key as an environment variable: `setx TIINGO_API_KEY "your_key"` (Windows). With the CSVs already cached, no key is needed.
- To switch assets in `har_volatility_backtest.py`, change `TICKER`.

## 1. Volatility forecasting (HAR models)

HAR regressions predict next-day volatility from daily, weekly (5-day) and monthly (22-day) averages, with HAC (Newey-West) standard errors. Forecasts are compared out of sample with a Diebold-Mariano test at 10, 22 and 44 lags.

| Comparison (2015–2026 test) | Asset | MSE improvement | DM z (10 / 22 / 44 lags) |
|---|---|---|---|
| HAR vs 22-day average | SPY | 7.6% | 2.68 / 2.23 / 1.83 |
| HAR vs 22-day average | QQQ | 3.5% | 2.79 (22 lags) |
| Parkinson (high-low) inputs vs close-to-close inputs | SPY | 18.6% | 3.79 / 3.72 / 4.15 |
| Parkinson inputs vs close-to-close inputs | QQQ | 22.5% | 4.61 / 4.10 / 4.16 |
| Adding relative volume | SPY | 1.7% | 4.45 / 5.60 / 5.90 |
| Adding a Kalman-filtered level | QQQ | 0.3% | not significant |
| Replacing daily input with Kalman level (pre-registered) | QQQ | −1.6% | −1.51 / −1.65 / −1.65 (fail) |

For comparison, the same inputs explain almost none of next-day **returns** (R² ≈ 0.003, vs ≈ 0.24 for volatility).

## 2. Volatility targeting

Position = 10% target volatility ÷ forecast volatility, capped at 1.0×, using the previous day's forecast. Costs: 2 bps per unit of turnover. Sharpe ratios exclude a risk-free rate.

| Asset | Strategy | Return | Vol | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| QQQ | Buy-and-hold | 16.5% | 22.2% | 0.74 | −35.1% |
| QQQ | Vol target, HAR | 10.9% | 13.5% | 0.81 | −24.3% |
| QQQ | Vol target, trailing 22d | 9.0% | 11.0% | 0.82 | −15.7% |
| SPY | Buy-and-hold | 11.8% | 17.7% | 0.67 | −33.7% |
| SPY | Vol target, HAR | 8.9% | 12.2% | 0.72 | −20.3% |
| SPY | Vol target, trailing 22d | 7.6% | 10.5% | 0.72 | −13.4% |
| IWM | Buy-and-hold | 8.1% | 22.4% | 0.36 | −41.1% |
| IWM | Vol target, HAR | 3.0% | 13.0% | 0.23 | −26.4% |
| IWM | Vol target, trailing 22d | 2.4% | 10.8% | 0.22 | −19.5% |
| TLT | Buy-and-hold | −1.0% | 14.7% | −0.07 | −48.3% |
| TLT | Vol target, HAR | −1.2% | 13.2% | −0.09 | −46.2% |
| TLT | Vol target, trailing 22d | −0.8% | 10.3% | −0.08 | −38.4% |
| GLD | Buy-and-hold | 8.9% | 16.6% | 0.54 | −34.9% |
| GLD | Vol target, trailing 22d | 6.7% | 10.6% | 0.63 | −17.4% |

**Findings:**
- Volatility targeting cut maximum drawdown sharply on the equity ETFs and gold; it helped least on TLT, whose 2022 loss was a slow decline rather than a volatility spike.
- It raised Sharpe on QQQ, SPY and GLD, lowered it on IWM, and left TLT about flat.
- HAR's better forecasts added no trading value over a simple 22-day trailing estimate.

## 3. Rejected signals (pre-registered)

Each signal had its pass rule written before testing. Return signals were screened with an information-coefficient (IC) test using HAC t-statistics at 1–120 day horizons, in both periods.

| Signal | Rule | Result |
|---|---|---|
| 12-month time-series momentum × vol target | Beat vol target alone on Sharpe and drawdown on ≥ 3 of 5 ETFs | 0 of 5 (fail) |
| Kalman filter on log(GLD/SLV), fitted | Usable oscillator | Fitted noise ratio made the level track the spread (fail) |
| Kalman oscillator, fixed smoothness, mean reversion | Test Sharpe > 0.5 after costs | Sharpe −0.26 test, −0.48 train; all IC \|t\| < 1.2 (fail) |
| Cross-asset phase-coherence measures (3 variants) | \|t\| > 2 at ≥ 2 horizons, same sign, both periods | No return signal; volatility link vanished after controlling for current volatility (fail) |
| Single-asset phase coherence and return-volume mutual information | \|t\| > 3 (stricter, for multiple testing) | 0 of 20 combinations (fail) |

Momentum detail (2015–2026, Sharpe / max drawdown):

| Asset | Vol target only | Momentum only | Momentum × vol target |
|---|---|---|---|
| QQQ | 0.82 / −15.7% | 0.77 / −28.6% | 0.81 / −11.7% |
| SPY | 0.72 / −13.4% | 0.55 / −26.7% | 0.62 / −16.7% |
| IWM | 0.22 / −19.5% | 0.23 / −28.4% | 0.13 / −18.3% |
| TLT | −0.08 / −38.4% | −0.29 / −36.8% | −0.36 / −32.9% |
| GLD | 0.63 / −17.4% | 0.42 / −29.8% | 0.54 / −23.5% |

## Limitations

- One test period (2015–2026) and five ETFs; Sharpe differences were not bootstrap-tested.
- Daily data only; costs are a flat estimate.
- SPY results informed several follow-up tests, so QQQ, IWM, TLT and GLD are the cleaner out-of-sample checks.
