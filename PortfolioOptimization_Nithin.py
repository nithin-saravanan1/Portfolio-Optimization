import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

#Settings
Period = "10y"
TradingDays = 252
HalflifeCov = 63
Rfr = 0.043
MaxWeight = 0.50
EquityPremium = 0.05
MuShrink = 0.5


#Input Portfolio
def get_tickers():
    """Ask for tickers until at least 2 are given."""
    while True:
        raw = input("Enter ticker symbols separated by spaces (e.g. AAPL MSFT NVDA): ")
        tickers = list(dict.fromkeys(raw.replace(",", " ").upper().split()))
        if len(tickers) >= 2:
            return tickers
        print("Please enter at least 2 tickers.")


def get_prices(tickers, period=Period):
    """Download adjusted closes; drop tickers with no data (typos), then missing days."""
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    missing = [t for t in tickers if t not in data.columns or data[t].isna().all()]
    if missing:
        print(f"No data for: {', '.join(missing)} - dropping them.")
        data = data.drop(columns=[t for t in missing if t in data.columns])
    return data.dropna()


#Mean and Covariance
def estimate_mu_cov(prices, halflife_cov=HalflifeCov):
    """mu: plain average over the full period. cov: exponentially weighted."""
    returns = prices.pct_change().dropna()
    mu = returns.mean()
    if halflife_cov is None:
        cov = returns.cov()
    else:
        cov = returns.ewm(halflife=halflife_cov).cov().loc[returns.index[-1]]
    cov = cov.loc[mu.index, mu.index]
    return mu * TradingDays, cov * TradingDays

def shrink_mu(mu, target, intensity):
    """Pull each expected return toward a target (0 = no change, 1 = all equal target)."""
    return (1 - intensity) * mu + intensity * target

#Portfolio Math
def port_return(w, mu):
    return w @ mu.values


def port_vol(w, cov):
    return np.sqrt(w @ cov.values @ w)


def sharpe(w, mu, cov, rf=Rfr):
    return (port_return(w, mu) - rf) / port_vol(w, cov)

#Optimizers
def _solve(objective, n, max_weight=MaxWeight, extra_constraints=(), warn=True):
    """Shared SLSQP setup: fully invested, long-only, capped weights."""
    cap = max(max_weight, 1 / n)   # with n stocks, a cap below 1/n can't add up to 100%
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_constraints]
    bounds = [(0, cap)] * n
    res = minimize(objective, np.ones(n) / n, method="SLSQP",
                   bounds=bounds, constraints=constraints, options={"maxiter": 500})
    if warn and not res.success:
        print("Warning: optimizer did not converge:", res.message)
    return res


def max_sharpe(mu, cov):
    return _solve(lambda w: -sharpe(w, mu, cov), len(mu)).x


def min_variance(cov):
    return _solve(lambda w: port_vol(w, cov), len(cov)).x


def equal_weight(n):
    return np.ones(n) / n


def efficient_frontier(mu, cov, points=40):
    w_mv = min_variance(cov)
    w_max_ret = _solve(lambda w: -port_return(w, mu), len(mu)).x   # highest return the cap allows
    targets = np.linspace(port_return(w_mv, mu), port_return(w_max_ret, mu), points)
    vols = []
    for target in targets:
        cons = [{"type": "eq", "fun": lambda w, t=target: port_return(w, mu) - t}]
        res = _solve(lambda w: port_vol(w, cov), len(mu), extra_constraints=cons, warn=False)
        vols.append(res.fun if res.success else np.nan)
    return np.array(vols), targets


#Output
def summarize(portfolios, mu, cov):
    """One table: weights plus return / vol / Sharpe / compound growth per portfolio."""
    table = pd.DataFrame(portfolios, index=mu.index)
    stats = {}
    for name, w in portfolios.items():
        r, v = port_return(w, mu), port_vol(w, cov)
        stats[name] = {"Exp. Return": r, "Volatility": v,
                       "Sharpe": sharpe(w, mu, cov), "Compound Growth": r - 0.5 * v ** 2}
    return pd.concat([table, pd.DataFrame(stats)])


def plot_frontier(portfolios, mu, cov):
    vols, rets = efficient_frontier(mu, cov)
    plt.plot(vols, rets, label="Efficient frontier")
    for name, w in portfolios.items():
        plt.scatter(port_vol(w, cov), port_return(w, mu), s=120, label=name)
    stock_vols = np.sqrt(np.diag(cov))
    plt.scatter(stock_vols, mu, alpha=0.5, label="Individual stocks")
    for t, v in zip(mu.index, stock_vols):
        plt.annotate(t, (v, mu[t]))
    plt.xlabel("Annual volatility")
    plt.ylabel("Annual expected return (shrunk)")
    plt.title("Efficient frontier")
    plt.legend()
    plt.tight_layout()
    import os
    os.makedirs("images", exist_ok=True)
    plt.savefig("images/efficient_frontier.png", dpi=150)
    plt.show()


#Main
def main():
    tickers = get_tickers()
    prices = get_prices(tickers)
    print(f"Data from {prices.index[0].date()} to {prices.index[-1].date()}")

    mu_raw, cov = estimate_mu_cov(prices)
    mu = shrink_mu(mu_raw, Rfr + EquityPremium, MuShrink)

    print("\nExpected returns (%)")
    print((pd.DataFrame({"Raw": mu_raw, "Shrunk": mu}) * 100).round(2).to_string())

    portfolios = {
        "Max Sharpe": max_sharpe(mu, cov),
        "Min Variance": min_variance(cov),
        "Equal Weight": equal_weight(len(mu)),
    }

    print("\nPortfolios")
    print(summarize(portfolios, mu, cov).round(4).to_string())

    plot_frontier(portfolios, mu, cov)


if __name__ == "__main__":
    main()
