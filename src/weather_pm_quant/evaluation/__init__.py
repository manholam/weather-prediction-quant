"""Forecast and probability evaluation: scores, inference, permutation tests, multiplicity."""

from weather_pm_quant.evaluation.inference import (
    BootstrapResult,
    DMResult,
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    minimum_detectable_difference,
    newey_west_variance,
    wilson_interval,
)
from weather_pm_quant.evaluation.lmsr import lmsr_cost, lmsr_prices
from weather_pm_quant.evaluation.multiplicity import (
    benjamini_hochberg,
    holm_bonferroni,
)
from weather_pm_quant.evaluation.permutation import (
    PermutationResult,
    cluster_label_test,
    day_swap_test,
    entry_shuffle_test,
)
from weather_pm_quant.evaluation.scores import (
    brier_score_categorical,
    crps_gaussian,
    log_score_categorical,
    mean_by_complete_date,
    mean_by_group,
    standardise,
    standardised_crps_gaussian,
)

__all__ = [
    "BootstrapResult",
    "DMResult",
    "PermutationResult",
    "benjamini_hochberg",
    "brier_score_categorical",
    "cluster_label_test",
    "crps_gaussian",
    "date_cluster_bootstrap",
    "day_swap_test",
    "diebold_mariano",
    "entry_shuffle_test",
    "hln_factor",
    "holm_bonferroni",
    "lmsr_cost",
    "lmsr_prices",
    "log_score_categorical",
    "mean_by_complete_date",
    "mean_by_group",
    "minimum_detectable_difference",
    "newey_west_variance",
    "standardise",
    "standardised_crps_gaussian",
    "wilson_interval",
]
