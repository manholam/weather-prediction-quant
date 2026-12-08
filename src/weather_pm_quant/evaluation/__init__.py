"""Forecast and probability evaluation: scoring rules, calibration, inference, multiplicity."""

from weather_pm_quant.evaluation.calibration import (
    MurphyDecomposition,
    ReliabilityCurve,
    murphy_decomposition,
    pit_gaussian,
    pit_histogram,
    reliability_curve,
)
from weather_pm_quant.evaluation.inference import (
    BootstrapResult,
    DMResult,
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    newey_west_variance,
    wilson_interval,
)
from weather_pm_quant.evaluation.lmsr import (
    LmsrSimulation,
    lmsr_cost,
    lmsr_prices,
    simulate_lmsr,
)
from weather_pm_quant.evaluation.market_skill import (
    FitWindow,
    WalkForward,
    brier_gain,
    bss_vs_market,
    fit_logistic,
    reliability_slope,
    walk_forward_recalibration,
)
from weather_pm_quant.evaluation.multiplicity import (
    benjamini_hochberg,
    empirical_max_null,
    max_stat_fwer,
    max_stat_hurdle,
)
from weather_pm_quant.evaluation.scores import (
    brier_score,
    crps_gaussian,
    log_score,
    log_score_categorical,
    mean_by_group,
    standardise,
    standardised_crps_gaussian,
)

__all__ = [
    "BootstrapResult",
    "DMResult",
    "FitWindow",
    "LmsrSimulation",
    "MurphyDecomposition",
    "ReliabilityCurve",
    "WalkForward",
    "benjamini_hochberg",
    "brier_gain",
    "brier_score",
    "bss_vs_market",
    "crps_gaussian",
    "date_cluster_bootstrap",
    "diebold_mariano",
    "empirical_max_null",
    "fit_logistic",
    "hln_factor",
    "lmsr_cost",
    "lmsr_prices",
    "log_score",
    "log_score_categorical",
    "max_stat_fwer",
    "max_stat_hurdle",
    "mean_by_group",
    "murphy_decomposition",
    "newey_west_variance",
    "pit_gaussian",
    "pit_histogram",
    "reliability_curve",
    "reliability_slope",
    "simulate_lmsr",
    "standardise",
    "standardised_crps_gaussian",
    "walk_forward_recalibration",
    "wilson_interval",
]
