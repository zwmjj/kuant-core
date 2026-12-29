"""Event-driven backtest on synthetic data: no network, no credentials.

The returns are random noise plus a common market factor, so the signal has
no real edge. This shows how the pieces connect; the numbers mean nothing.

Run:
    python examples/02_offline_synthetic.py
"""
import numpy as np
import pandas as pd

from qf import build_factor_signal, run_event_driven


def make_data(n_months=120, n_assets=80, seed=42):
    """Build the subset of the prepare_data() dictionary that mom12 needs."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-31", periods=n_months, freq="ME")
    market = rng.normal(0.006, 0.04, n_months)
    noise = rng.normal(0.0, 0.06, (n_months, n_assets))
    returns = pd.DataFrame(market[:, None] + noise, index=dates,
                           columns=range(1, n_assets + 1))
    prices = 50 * (1 + returns).cumprod()
    shares = rng.uniform(1e6, 1e8, n_assets)
    return {
        "prices": prices,
        "returns": returns,
        "mktcap": prices * shares,
        "ccm_fund": None,  # only used by the fundamental factors
        "rf": pd.Series(0.002, index=dates),
        "spy_ret": pd.Series(market, index=dates),
    }


def main():
    data = make_data()
    signal = build_factor_signal("mom12", data, cap_quantile=0.25)
    result, metrics = run_event_driven(data, signal, long_n=10, short_n=10,
                                       verbose=False)
    print(f"months   = {len(result.returns)}")
    print(f"Sharpe   = {metrics['sharpe']:+.2f}")
    print(f"CAGR     = {metrics['cagr']:+.1%}")
    print(f"Max DD   = {metrics['max_drawdown']:.1%}")
    return metrics


if __name__ == "__main__":
    main()
