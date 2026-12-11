# Portfolio Risk Analyzer: Where Is the Risk in My Portfolio, and How Do I Reduce It?

Give it a list of positions and it answers three questions:
- **Where is the risk?** Each position's share of volatility and of expected shortfall, against its share of the money.
- **What drives it?** A factor model splits the variance into market, style, sector, country, macro and stock-specific risk.
- **How do I reduce it?** Ranked hedges with liquid ETFs, which positions to trim, an equal-risk rebalance, stress tests, and the cost of index put protection.

Everything runs on weekly USD returns from Yahoo Finance for my 85-company universe and 53 ETFs. The app recomputes all of it in the browser for any portfolio you type in.

All numbers come from `outputs/metrics.json`.

![Python](https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![JavaScript](https://img.shields.io/badge/javascript-%23323330.svg?style=flat-square&logo=javascript&logoColor=%23F7DF1E)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=flat-square&logo=plotly&logoColor=white)

> **The portfolio is an example.** `data/portfolio.csv` holds $100,000 across 16 companies of my universe, tilted to US technology with some Latin America. I chose it to show concentrated risk; it is not a recommendation or my actual holdings. The app accepts any mix of the 85 companies. The universe is mostly mega caps, so market and growth risk dominate almost any portfolio built from it.

![Risk contributions](outputs/charts/risk_contributions.png)

**What the analysis finds for the example portfolio** (260 weeks, December 2021 to December 2026, Ledoit-Wolf covariance):
- **Volatility is 25.5% a year.**
  - One-week VaR at 97.5% is 6.1% (6.9% under a normal distribution).
  - Expected shortfall is 8.3%, the average of the worst 7 weeks.
  - Beta to the S&P 500 is 1.28.
- **Risk is more concentrated than the money.**
  - NVIDIA is 15% of the value but 24.3% of the volatility and 26.4% of the expected shortfall.
  - Sixteen positions behave like 9.4 equal bets by risk share. The diversification ratio is 1.54.
  - Colombian banks and oil (CIB, Ecopetrol) and Visa are 10% of the value but 3.3% of the volatility.
- **It is mostly one bet.**
  - In the factor model, 63.8% of the variance is the world market (exposure 1.09).
  - 20.7% is style, almost all of it a growth tilt (value-minus-growth exposure -0.59).
  - 8.5% is sector and 7.1% stock-specific.
  - Country and macro factors barely register.
- **Hedging works, but simple hedges hold up better.**
  - On the full window, shorting US growth (VUG) worth 107% of the portfolio cuts volatility by 65%, from 25.5% to 8.9%. Adding QQQ and Brazil takes it to 7.9%.
  - Fitted on 2021 to 2023 and frozen for 2024 to 2026:
    - a single QQQ hedge kept volatility at 8.5% (from 23.2% unhedged);
    - the S&P 500 beta hedge kept it at 9.5%;
    - the two- and three-ETF hedges that looked better in sample did worse out of sample (11.1% and 9.3%).
- **Trimming helps less than hedging.**
  - Selling a quarter of NVIDIA only takes volatility to 23.9%.
  - Equal risk contribution weights for the same 16 names give 21.1%. That means cutting NVIDIA from 15% to 3.8% and raising Visa, Ecopetrol and the Colombian bank to about three times their weight.
- **Stress.**
  - The portfolio lost 33.1% in the COVID crash (world equities -32.1%), 40.1% in the 2022 rate shock (world -26.0%) and 22.7% in the 2025 tariff sell-off (world -14.3%).
  - In correlated factor shocks, a 20% world sell-off costs 25.9%, a 10% tech underperformance 12.9%, and a 5% dollar rally 7.0%.
- **Tail insurance is expensive.**
  - Three-month S&P 500 puts 10% out of the money, sized to the 1.28 beta, cost 1.6% of the portfolio per quarter: 6.5% a year if rolled, at a VIX of 26.2.
  - At expiry they cap a 20% to 40% index fall at about -14.4%.

![Factor attribution](outputs/charts/factor_attribution.png)

---

## Why this project

**The problem.** A portfolio's weights hide its risk. A 15% position in a volatile stock that moves with the rest of the book can carry a quarter of the risk. A dozen "different" stocks can be one bet on the market and on growth.

**What this project does:**
- **Additive risk shares.** Every number adds up: Euler contributions sum to the volatility, expected-shortfall contributions to the shortfall, factor shares plus specific to 100%.
- **Factors that can be traded.** The factors are ETFs and ETF spreads, so every exposure has a hedge that can actually be placed.
- **Tested advice.** Hedges are fitted on one period and checked on the next. The covariance estimators are backtested as VaR forecasts.
- **Your own portfolio.** The same engine runs in the browser, mirrored in JavaScript and checked against Python.

**How it relates to my other projects.** It uses the same 85 companies as [portfolio-optimizer](https://github.com/tomasalarcon10/portfolio-optimizer), which builds portfolios; this project takes any portfolio as given and asks where its risk is.

## Data (`src/fetch.py`, run on my computer)

**Prices.** Yahoo Finance through yfinance, daily from January 2019, total-return (dividends reinvested), for:
- the 85 companies;
- 53 ETFs (`data/instruments.json`): world (ACWI), S&P 500, Nasdaq-100, style ETFs, the 11 SPDR sectors plus semiconductors, 22 country ETFs, Treasuries, gold, oil, the dollar index and three currencies;
- the VIX and the 13-week T-bill rate;
- 10 exchange rates.

**Gaps.** IHC, FAB and e& (Abu Dhabi) and the Colombia ETF (GXG) have no history on Yahoo. Colombian stocks use the Latin America 40 ETF (ILF) as their country factor.

**Returns.**
- Friday closes, local prices converted to USD, simple weekly returns.
- The download day is dropped (its close may be intraday), and so is the unfinished week.
- Weekly data avoids the false low correlations between markets that close at different hours.

**Raw data.** `data/raw/` is not committed. `python src/fetch.py` downloads it.

## Method

### Covariance (`src/risk.py`)

**Three estimators.**
- **Sample.** The usual estimator.
- **EWMA.** Lambda 0.95, about a 13-week half-life, zero mean.
- **Ledoit-Wolf (2004).** Shrinks the sample covariance towards a scaled identity with the optimal intensity (3.9% for the example's 16 holdings).

**Which one the analysis uses.** Ledoit-Wolf, because the hedge search estimates 69 assets on 260 weeks.

**Backtest** (`var_backtest.png`).
- **Setup.** Each week from the 105th, the trailing 104 weeks forecast the next week's volatility and 97.5% VaR, giving 156 forecasts.
- **Calibration.** The standard deviation of returns divided by forecast volatility is 1.00 for sample, 1.04 for Ledoit-Wolf and 1.07 for EWMA; 1 is perfectly calibrated.
- **VaR exceptions.** 2, 4 and 4 (3.9 expected). The Kupiec test rejects none.
- **Verdict.** On this portfolio and period the plain sample covariance forecast as well as the alternatives.

![VaR backtest](outputs/charts/var_backtest.png)

### Decomposition

**Volatility (Euler split).**
- Marginal contribution: (Sw)_i / sigma.
- Contribution: w_i (Sw)_i / sigma.
- Diversification ratio: the sum of stand-alone volatilities over portfolio volatility.
- Effective bets: 1 / sum of squared risk shares.

**Expected shortfall (historical, 97.5%).** Over the weeks at or beyond the VaR, each asset's average contribution w_i r_i. These sum to the shortfall.

### Factor model (`src/data.py`)

**Factors.** 43, all built from ETFs:
- **world market:** ACWI;
- **five styles:** small minus large (IWM - SPY), value minus growth (VTV - VUG), momentum, quality and minimum volatility (each minus SPY);
- **sectors:** sector ETF minus SPY;
- **countries:** country ETF minus ACWI;
- **macro:** Treasuries, gold, oil and the dollar.

**Fit.** Each stock is regressed (OLS, weekly, its full history) on the market, the styles, the macro factors, its own sector and, outside the US, its own country. Median R-squared across the universe is 0.59.

**Risk.**
- **Model covariance.** B F B' + D.
- **Contributions.** The portfolio's exposure x = B'w gives factor contributions x_k (F x)_k and specific risk sum w_i^2 d_i.

**Stress tests.**
- **Factor shocks.** The shocked factor moves as given and every other factor moves by its conditional expectation F_.s F_ss^-1 shock.
- **Historical windows.** Actual returns; for stocks not yet listed (Palantir and Nu in March 2020), the factor-model return without alpha.

### Hedges and rebalancing

**Minimum-variance hedge.** For a set of instruments, h = -S_hh^-1 S_hp w.

**Greedy search.** Over all 53 ETFs, the search adds the instrument that cuts variance most, re-optimising all hedge sizes, up to three. The 3D chart shows the valley for the two-ETF hedge: VUG and QQQ are close substitutes, so many mixes reach nearly the same volatility.

**Trims and rebalancing.**
- **Trim.** Volatility after selling 25% of a position into cash.
- **Equal risk contribution.** Cyclical coordinate descent (Griveau-Billion, Richard and Roncalli, 2013).

**Puts.** Black-Scholes, with the VIX as the volatility and the T-bill as the rate, valued at expiry.

![Hedges out of sample](outputs/charts/hedges_out_of_sample.png)

![Hedge valley](outputs/charts/hedge_bowl_3d.png)

![Stress tests](outputs/charts/stress_tests.png)

## The app (`outputs/risk_app.html`)

**One self-contained page** (Plotly loads from a CDN).

**Inputs.**
- **Positions.** Edit them in USD, or add any of the 85 companies.
- **Covariance.** Choose the estimator.

**Output, recomputed instantly:**
- volatility, VaR, expected shortfall, beta, diversification ratio and effective bets;
- risk shares by position (volatility and expected shortfall);
- variance by factor group and the top factors;
- the hedge ladder with short notionals;
- trims and the equal-risk rebalance;
- historical and factor stress tests;
- the put-protection cost;
- five plain-language recommendations.

**History window.** The analysis uses the common history of the positions, so adding a recent listing shortens it.

## Files

| Path | What it is |
|---|---|
| `data/universe.json` | My 85 companies |
| `data/instruments.json` | 53 ETFs, their role, and each stock's sector and country ETF |
| `data/portfolio.csv` | The example portfolio (ticker, value in USD) |
| `data/raw/` | Downloaded prices (not committed; run `src/fetch.py`) |
| `src/fetch.py` | Price download |
| `src/data.py` | Weekly USD returns, factor returns, factor model |
| `src/risk.py` | Covariance estimators, decomposition, tail risk, factor risk, stress, hedges, ERC, puts |
| `src/pipeline.py` | Everything that depends on the holdings (the twin of the app's `analyze`) |
| `src/report.py` | Runs the example; adds the VaR backtest and the out-of-sample hedge test; writes `outputs/metrics.json` |
| `src/charts.py` | Charts (PNG and interactive HTML in `outputs/charts/`) |
| `src/build_app.py`, `app/` | The page and `engine.js`, the JavaScript twin of `risk.py` and `pipeline.py` |
| `src/parity.py`, `tests/` | Python tests and the JavaScript parity and browser test |

## Reproduce

```
pip install -r requirements.txt
python src/fetch.py
python src/report.py                       # or: python src/report.py my_portfolio.csv
pytest -q tests
node tests/parity_test.js                  # Playwright
```

## Verification

**11 tests pass.** They cover:
- sample and EWMA covariances against numpy;
- Ledoit-Wolf against scikit-learn (intensity and matrix);
- Euler contributions summing to volatility, and the marginal contribution against a finite difference;
- expected-shortfall contributions summing to the shortfall;
- quantiles and the inverse normal;
- factor variance equal to w'(BFB' + D)w;
- the conditional stress;
- the one-instrument hedge equal to the regression beta;
- equal risk contributions;
- the normal CDF, erfc and put-call parity;
- the metrics' internal consistency.

**Parity:** `engine.js` reproduces `pipeline.py` on 2,491 values, worst relative gap 7.2e-15:
- the example portfolio under all three estimators;
- four random portfolios drawn with Mulberry32 in both languages.

The test then opens the page in Chromium, removes NVIDIA, and checks the page's volatility against Python.

## Limitations

- **History is short for some names.** The window is the positions' common history (five years here, because Nu listed in December 2021). Covariances and hedges reflect that period.
- **Linear and static.** Hedge ratios and factor betas are constant over the window. ETF shorts carry borrowing costs and tracking error that are not modelled, and the hedged volatility assumes the hedge is held unchanged.
- **Put pricing ignores skew.** The VIX understates the implied volatility of out-of-the-money puts, so the real cost is higher. The scenarios use only the beta-driven move.
- **Factors are proxies.** ETF spreads are not pure factors; the value-minus-growth spread, for example, also carries sector differences.
- **Selection.** The universe is 85 large companies chosen today, and the example portfolio is hand-built.

## Development process and use of AI

I built this project with Claude (Anthropic) as a coding assistant. I chose the question, the ETF factor set, the example portfolio and the tests of the advice (out-of-sample hedges, VaR backtest). Claude wrote most of the code under my direction.

The data changed three things:
- **Colombia.** Yahoo has no Colombia ETF, so Colombian stocks use the Latin America ETF.
- **Late listings.** Nu and Palantir listed late, so the window became the common history, and historical stress uses factor-model proxies before listing.
- **Equal risk contribution.** My first solver did not converge when assets were negatively correlated; it was replaced with the published coordinate-descent algorithm.

## Sources

- Yahoo Finance, through the yfinance library. https://github.com/ranaroussi/yfinance
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2).
- J.P. Morgan and Reuters (1996). *RiskMetrics Technical Document*, 4th ed.
- Litterman, R. (1996). Hot spots and hedges. *Journal of Portfolio Management* 23 (special issue).
- Acerbi, C. and Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking and Finance* 26(7).
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2).
- Griveau-Billion, T., Richard, J.-C. and Roncalli, T. (2013). A fast algorithm for computing high-dimensional risk parity portfolios. SSRN 2325255.
- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy* 81(3).
