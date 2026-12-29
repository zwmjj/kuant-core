# kuant-core

Quantitative research framework. Event-driven backtester,
factor library, risk toolkit, walk-forward CV, multi-asset portfolio
construction. Extracted from the Kuant research platform as a
standalone pip-installable library.

## Ecosystem

This is one of **six open-source repositories** that together form a
complete quant research platform. Total ~55,000 LOC, MIT licensed.

| Repo | Role | LOC |
|---|---|---|
| [`alt-data-research`](https://github.com/zwmjj/alt-data-research) | SEC NLP + 13F alt-data alpha — combined ICIR 0.80 in-sample; component signs fitted on the same sample, so the t-stat is not a significance test | ~2.5k |
| [`kuant-research`](https://github.com/zwmjj/kuant-research) | 14 reproducible empirical studies with committed expected outputs | ~3k |
| **`kuant-core`** (this repo) | Production quant research library — 28+ factors, walk-forward CV, 5 cost models, US + CN A-share | ~20k |
| [`kuant-strategies`](https://github.com/zwmjj/kuant-strategies) | 24 modules built on kuant-core: momentum, mean-rev, crypto, options, ML, alt-data | ~17k |
| [`kuant-api`](https://github.com/zwmjj/kuant-api) | FastAPI research backend — 16 routers, Monaco IDE backend, HMAC token auth | ~5k |
| [`kuant-web`](https://github.com/zwmjj/kuant-web) | Next.js 16 + Tailwind + Recharts dashboard — 20 panels | ~7k |

## Scope

- **Data loaders**: WRDS CRSP monthly, Compustat fundamentals, Alpaca
  historical, Kenneth French FF5, akshare A-share, optional Alpaca
  live feeds (no order flow — `live_executor.py` deliberately left
  out of this public package).
- **Factor library**: 28+ factors across momentum, value, quality,
  volatility, interaction, orthogonalization, A-share. See
  `qf/signals.py` for the full list.
- **Event-driven backtester**: `qf/backtest.py` — monthly rebalance,
  turnover-penalty signal blending, full cost model with 5 variants
  (fixed / tiered / sqrt-impact / linear / full).
- **Portfolio construction**: `qf/portfolio.py` — covariance
  estimators (sample, shrinkage, Ledoit-Wolf), min-variance and
  mean-variance optimizers with box / sector / turnover constraints.
- **Risk toolkit**: `qf/risk.py` — Sharpe / Sortino / Calmar, VaR /
  CVaR, max drawdown, tail risk, gate-check system for SOP-compliant
  deployment.
- **Walk-forward CV**: `qf/stat_toolkit.py` — standard walk-forward
  cross-validation with IS/OOS split, rolling Sharpe, fundamental-law
  decomposition, and Deflated Sharpe Ratio.
- **Attribution**: `qf/attribution.py` — Fama-French 5-factor
  regression with Newey-West standard errors.
- **Stress testing**: `qf/stress.py` — replay against 2008 GFC,
  2020 COVID, 2022 tech sell-off, plus cost sensitivity.
- **Visualization**: `qf/viz.py` — equity curves, drawdowns, IC
  time series, quintile sort plots, tearsheet generation.
- **Multi-market**: same engine runs US (CRSP + Compustat) and China
  A-share (baostock + akshare intraday) universes.

## Install

Not published on PyPI. Install from GitHub:

```bash
# core only (numpy + pandas + scipy + matplotlib + sklearn + statsmodels)
pip install "kuant-core @ git+https://github.com/zwmjj/kuant-core.git"

# with extras: us-data (WRDS, yfinance), cn-data, ml, alpaca, or full
pip install "kuant-core[us-data] @ git+https://github.com/zwmjj/kuant-core.git"
```

## Quickstart

Runs offline on synthetic data, with no credentials
([`examples/02_offline_synthetic.py`](examples/02_offline_synthetic.py)):

```bash
git clone https://github.com/zwmjj/kuant-core && cd kuant-core
pip install .
python examples/02_offline_synthetic.py
```

On real data, with WRDS credentials (`WRDS_USERNAME` / `WRDS_PASSWORD`)
and the `us-data` extra:

```python
from qf import prepare_data, build_factor_signal, run_event_driven

data = prepare_data()                           # WRDS CRSP + Compustat
signal = build_factor_signal('gpa', data)       # gross profitability
result, metrics = run_event_driven(data, signal, turnover_penalty=0.25)
print(f"Sharpe={metrics['sharpe']:.3f}, CAGR={metrics['cagr']:.2%}")
```

`Framework().run(strategy)` runs the full pipeline (backtest, attribution,
gate checks, stress test, report) for any `BaseStrategy` instance.

## What a reported figure is, and is not

- **Backtest output, not a track record.** Nothing here is a live or
  paper-traded result.
- **Costs are modelled.** `run_event_driven` charges commission, spread,
  impact and short borrow through `ExecutionHandler`, using the parameters
  you pass. It does not know your real fills.
- **Out-of-sample only if you make it so.** `run_event_driven` reports the
  full sample. Use `WalkForwardCV` for a walk-forward split.
- **The synthetic example has no edge by construction.** Its Sharpe ratio
  shows that the code runs and nothing more.

## Markets

- **US equities:** `qf/data.py` (CRSP, Compustat, yfinance).
- **China A-shares:** `qf/data_cn.py` (CSI 300 constituents, monthly) and
  `qf/data_cn_intraday.py` (minute bars).
- **Not covered:** futures contracts. There is no roll, basis or margin
  model.

For a finished US versus China comparison with committed data, see
[study 11 in `kuant-research`](https://github.com/zwmjj/kuant-research/tree/main/research/11_cross_market_robustness).

## Design notes

1. **Event-driven, not vectorized.** The backtester iterates one period
   at a time so you can plug in arbitrary stateful rebalance logic
   (regime switching, drawdown control, vol targeting) without
   rewriting the engine. Vectorized backtests are faster but every
   real desk eventually needs the event-driven path — this library
   starts there.

2. **Turnover penalty is a first-class citizen.** Every backtest
   takes a `turnover_penalty` parameter that shrinks signal changes
   before ranking. This makes cost-robustness testing trivial — sweep
   the penalty from 0 to 1 and watch the Sharpe curve.

3. **Walk-forward CV is the default validation protocol.** Not
   in-sample Sharpe. `qf/stat_toolkit.py` ships `WalkForwardCV` with
   configurable train/test windows, and `qf/risk.GateCheck` runs the
   SOP-compliant gate-check system on every strategy before it's
   considered tradable.

4. **Multi-market, single-engine.** The same `prepare_data()` /
   `build_factor_signal` / `run_event_driven` trio runs unchanged on
   US and China A-share universes — swap the data loader and the
   rest of the pipeline is agnostic.

5. **Cost model sanity.** `qf/costs.py` implements 5 execution-cost
   variants (fixed bps, tiered by venue, sqrt-impact, linear-impact,
   and the full Kyle/Almgren-Chriss model). Studies that look like
   alpha under the fixed model often disappear under sqrt-impact —
   this library makes that comparison one line.

## What's NOT in this package

- **Live order execution** (`live_executor.py`, `alpaca_bridge.py`) —
  kept private in the `kuant` platform. This library is for research
  and backtesting; live trading needs its own operational discipline
  that doesn't belong in a public package.
- **Per-strategy implementations** — see the companion
  [`kuant-strategies`](https://github.com/zwmjj/kuant-strategies)
  repo for the strategy modules that depend on this library.
- **Web UI, FastAPI backend, scheduled cron** — see
  [`kuant-api`](https://github.com/zwmjj/kuant-api) and
  [`kuant-web`](https://github.com/zwmjj/kuant-web).

## Project layout

```
kuant-core/
├── qf/                             # the package
│   ├── __init__.py                 # public API facade
│   ├── data.py                     # WRDS / CRSP / Compustat / yfinance
│   ├── data_cn.py                  # A-share (baostock monthly)
│   ├── data_cn_intraday.py         # A-share intraday (akshare minute bars)
│   ├── data_alpaca.py              # Alpaca historical / live data feed (no orders)
│   ├── data_stream.py              # real-time streaming bars
│   ├── signals.py                  # 28+ factor signal library
│   ├── signals_advanced.py         # interaction, orthogonal, regime-adjusted
│   ├── signals_alpha.py            # alpha-specific composites
│   ├── signals_cn.py               # A-share factors
│   ├── signals_daily.py            # daily-frequency signal generators
│   ├── signals_macro.py            # macro regime signals
│   ├── signals_news.py             # news sentiment signals
│   ├── signals_options.py          # options-implied signals
│   ├── signals_screener.py         # cross-sectional screening
│   ├── signals_realtime.py         # streaming signal pipelines
│   ├── strategy.py                 # BaseStrategy abstract class
│   ├── strategy_crypto.py          # crypto-specific base
│   ├── multi_strategy.py           # strategy composition
│   ├── backtest.py                 # event-driven engine + BacktestResult
│   ├── costs.py                    # 5 cost models + ExecutionHandler
│   ├── portfolio.py                # covariance + portfolio optimization
│   ├── optimizer.py                # vol target / DD control / risk parity
│   ├── factor_analysis.py          # IC / ICIR / quantile analytics
│   ├── factor_importance.py        # SHAP-style importance for blends
│   ├── attribution.py              # FF5 regression with Newey-West
│   ├── risk.py                     # RiskAnalyzer + GateCheck
│   ├── risk_manager.py             # live-risk monitoring primitives
│   ├── anomaly_detector.py         # return-series anomaly detection
│   ├── regime_detector.py          # macro regime classification
│   ├── stress.py                   # crisis replay + cost sensitivity
│   ├── stat_toolkit.py             # walk-forward CV + GSA audit
│   ├── framework.py                # Framework facade + one-line runner
│   └── viz.py                      # tearsheet + plots
├── tests/                          # pytest suite
├── examples/                       # minimal runnable examples
├── pyproject.toml
├── README.md
└── LICENSE
```

## License

MIT. Data dependencies have their own terms:
- WRDS / CRSP / Compustat: academic license, NOT redistributed by
  this library — users need their own WRDS subscription
- Kenneth French data library: free for academic use
- akshare: free (scrapes public Sina/Tencent endpoints)
- yfinance, pandas-datareader: free, best-effort terms of service
