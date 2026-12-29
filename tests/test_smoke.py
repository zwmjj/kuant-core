"""Import smoke test — verifies the public API surface loads cleanly."""
import pytest


def test_core_imports():
    """Top-level qf imports should all resolve."""
    import qf  # noqa: F401
    from qf import (
        Framework,
        BacktestResult,
        DataLoader,
        SignalGenerator,
        BaseStrategy,
        CovarianceEstimator,
        PortfolioOptimizer,
        ExecutionHandler,
        RiskAnalyzer,
        GateCheck,
        AttributionAnalyzer,
        StressTest,
    )


def test_signals_module():
    from qf.signals import build_signal, build_factor_signal, ALL_FACTORS
    assert len(ALL_FACTORS) >= 10


def test_costs_module():
    from qf.costs import ExecutionHandler
    eh = ExecutionHandler(cost_model="sqrt")
    assert eh is not None


def test_risk_module():
    from qf.risk import GateCheck
    gc = GateCheck()
    gc.check("Sharpe > 1", 1.5, 1.0, ">", "Test")
    summary = gc.summary()
    assert summary["n_pass"] == 1
    assert summary["n_total"] == 1


def test_import_without_wrds():
    """`import qf` must work on a core-only install."""
    import subprocess
    import sys
    code = "import sys; sys.modules['wrds'] = None; import qf"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_offline_example_runs():
    """The README quickstart must keep working."""
    import math
    import pathlib
    import runpy
    path = pathlib.Path(__file__).parents[1] / "examples" / "02_offline_synthetic.py"
    metrics = runpy.run_path(str(path))["main"]()
    assert math.isfinite(metrics["sharpe"])
