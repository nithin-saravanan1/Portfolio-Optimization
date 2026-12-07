# Portfolio Optimization with Shrinkage

A mean-variance portfolio optimizer in Python that is built around one problem: **historical returns are a noisy forecast of future returns, and an optimizer amplifies that noise.** The model takes any set of tickers, estimates expected returns and risk, corrects the expected returns with shrinkage, and compares three portfolios: maximum Sharpe ratio, minimum variance, and equal weight.

![Efficient frontier](images/efficient_frontier.png)
<!-- Save the frontier plot from a run as images/efficient_frontier.png -->

---

## What it does

1. **Takes user input**: any number of tickers (at least 2).
2. **Downloads 10 years of adjusted daily prices** from Yahoo Finance and drops tickers with no data.
3. **Estimates inputs**:
   - Expected returns: plain average of daily simple returns over the full period, annualized.
   - Covariance: exponentially weighted (63-day half-life), annualized, so risk reflects the current volatility regime.
4. **Shrinks expected returns** toward a long-run market expectation (risk-free rate + equity risk premium).
5. **Optimizes** a long-only, fully invested portfolio with a per-stock position cap:
   - Maximum Sharpe ratio
   - Minimum variance
   - Equal weight (benchmark)
6. **Reports** weights, expected return, volatility, Sharpe ratio, and estimated compound growth for each portfolio, and plots the efficient frontier.

---

## Methodology

### Portfolio math

For weights **w**, expected returns **μ** and covariance matrix **Σ**:

```
Portfolio return       R_p = w · μ
Portfolio volatility   σ_p = √(wᵀ Σ w)
Sharpe ratio           (R_p − r_f) / σ_p
```

Optimization uses `scipy.optimize.minimize` (SLSQP) with the constraints:

- Weights sum to 1 (fully invested)
- 0 ≤ each weight ≤ the cap (long-only, capped; the cap is raised to 1/n automatically if it is set too low to be feasible)

### Design decisions

**1. Simple returns, not log returns, for the optimizer.**
A portfolio's return is exactly the weighted sum of its holdings' *simple* returns, which is what R_p = w · μ assumes. Log returns only add up correctly over time, not across assets, so using them here understates expected returns, most of all for volatile stocks. Both expected returns and covariance use simple returns so the inputs are consistent.

**2. Recency weighting for risk, not for returns.**
Volatility clusters, so recent data is informative about near-term risk, and covariance can be estimated accurately from a short window. The covariance matrix therefore uses an exponentially weighted estimate. Expected returns do not: a 63-day half-life would base them on roughly the last six months, making the noisiest input even noisier. They use a plain average over the full 10 years.

**3. Shrinkage of expected returns.**
With 30% annual volatility and 5 years of data, the standard error of a stock's average return is about 13 percentage points, so raw historical means are unreliable. Unadjusted, the optimizer piles into whichever stock had the luckiest recent stretch (the "error maximization" problem). Each estimate is pulled toward a common target:

```
μ_shrunk = (1 − λ) × μ_historical + λ × (r_f + ERP)
```

- The target uses a 5% equity risk premium, in line with Damodaran's implied ERP of about 4.2% (late 2026) converted to an arithmetic return.
- λ = 0.5 by default. Shrinkage keeps the ranking of stocks but scales every difference between them by (1 − λ), which leads to more diversified weights.
- At λ = 1 every stock has the same expected return, and the max Sharpe portfolio becomes the minimum variance portfolio. The intensity is effectively a slider between "trust the return forecasts" and "only manage risk."

**4. Compound growth alongside expected return.**
The arithmetic expected return overstates what a volatile portfolio compounds to over time. Each portfolio also reports **R_p − ½ σ_p²** as an estimate of long-run geometric growth.

---

## Results

<!-- Replace with your own run. Example layout: -->

Tickers: `AAPL MSFT NVDA ...` · Data: `YYYY-MM-DD` to `YYYY-MM-DD`

Tickers: `AAPL AMD AMZN ANET GOOG JNJ LLY META MSFT MU NVDA TSLA` · Data: `2016-12-05` to `2026-12-04`

| | Max Sharpe | Min Variance | Equal Weight |
|---|---|---|---|
| Expected return | 22.1% | 15.8% | 23.0% |
| Volatility | 19.7% | 15.9% | 31.3% |
| Sharpe ratio | 0.90 | 0.72 | 0.60 |
| Compound growth | 20.1% | 14.5% | 18.1% |

**Weights**

| Ticker | Max Sharpe | Min Variance | Equal Weight |
|---|---|---|---|
| AAPL | 36.4% | 21.5% | 8.3% |
| AMD | 0.3% | 0.0% | 8.3% |
| AMZN | 0.0% | 0.2% | 8.3% |
| ANET | 5.2% | 0.0% | 8.3% |
| GOOG | 7.4% | 11.2% | 8.3% |
| JNJ | 0.0% | 42.6% | 8.3% |
| LLY | 31.9% | 3.4% | 8.3% |
| META | 0.0% | 6.6% | 8.3% |
| MSFT | 8.7% | 12.0% | 8.3% |
| MU | 0.0% | 2.6% | 8.3% |
| NVDA | 3.5% | 0.0% | 8.3% |
| TSLA | 6.6% | 0.0% | 8.3% |
**Observations:**
<!-- e.g. how much shrinkage changed the expected returns, how concentrated
max Sharpe is with and without the cap, how close equal weight comes. -->

---

## How to run

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
python PortfolioOptimization_Nithin.py
```

Enter tickers when prompted:

```
Enter ticker symbols separated by spaces (e.g. AAPL MSFT NVDA): AAPL MSFT NVDA JPM XOM
```

### Settings

All model choices are set at the top of the script:

| Setting | Default | Meaning |
|---|---|---|
| `Period` | `"10y"` | Price history used for estimation |
| `HalflifeCov` | `63` | Half-life in days for the covariance estimate (`None` = plain) |
| `Rfr` | `0.043` | Risk-free rate |
| `EquityPremium` | `0.05` | Equity risk premium used in the shrinkage target |
| `MuShrink` | `0.5` | Shrinkage intensity (0 = trust history, 1 = ignore it) |
| `MaxWeight` | `0.50` | Maximum weight per stock |

---

## Code structure

```
get_tickers()          user input, cleaned and de-duplicated
get_prices()           download prices, drop tickers with no data
estimate_mu_cov()      annualized expected returns and EW covariance
shrink_mu()            pull expected returns toward the target
port_return / port_vol / sharpe
max_sharpe() / min_variance() / equal_weight()
efficient_frontier()
summarize() / plot_frontier()
main()                 runs the pipeline
```

---

## Limitations

- **In-sample only.** The reported Sharpe ratios come from the same data used to fit the model, so they overstate real performance. Shrinkage deliberately lowers these numbers in exchange for more reliable out-of-sample behavior, which this version does not yet measure.
- **Survivorship bias.** Tickers chosen today are, by construction, companies that survived and often did well over the sample.
- **One-period model.** No rebalancing, transaction costs, or taxes.
- **Single shrinkage target.** Every stock is pulled toward the same expected return regardless of its market risk.

## Next steps

- [ ] **Walk-forward backtest**: re-estimate monthly on a rolling window, hold for the next period, and compare against equal weight and SPY after transaction costs.
- [ ] **Shrinkage intensity test**: plot out-of-sample Sharpe against λ from 0 to 1.
- [ ] **CAPM-based target**: shrink each stock toward r_f + β × ERP instead of a single number.
- [ ] **Covariance shrinkage** (Ledoit-Wolf) for larger universes.
- [ ] **Black-Litterman**: combine equilibrium returns with explicit views.

---

## Built with

Python · pandas · NumPy · SciPy · yfinance · Matplotlib

**Author:** Nithin Saravanan, Finance & Business Analytics, Indiana University Kelley School of Business
