"""Climatology, Gaussian EMOS and the rolling skill study."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import approx_fprime

from weather_pm_quant.evaluation import crps_gaussian, hln_factor
from weather_pm_quant.forecast import skill as skill_mod
from weather_pm_quant.forecast.climatology import climatology
from weather_pm_quant.forecast.emos import EmosFit, _objective, fit_emos
from weather_pm_quant.forecast.skill import (
    hac_interval,
    newey_west_lags,
    pooled_skill,
    read_decision_times,
    read_scoring_truth,
    rolling_forecasts,
    run,
)
from weather_pm_quant.ingest.noaa import with_known_at
from weather_pm_quant.reporting import golden
from weather_pm_quant.store import Store


def _days(start: date, n: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


class TestClimatology:
    def test_recovers_seasonal_mean_and_sd(self) -> None:
        rng = np.random.default_rng(1)
        days = _days(date(2020, 1, 1), 6 * 366)
        doy = np.array([d.timetuple().tm_yday for d in days])
        truth = 15.0 + 10.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        y = truth + rng.normal(0.0, 3.0, len(days))
        mean, sd = climatology(days, y, [date(2030, 7, 15)], half_window=7)
        expected = 15.0 + 10.0 * np.sin(2 * np.pi * (196 - 110) / 365.25)
        assert mean[0] == pytest.approx(expected, abs=0.7)
        assert sd[0] == pytest.approx(3.0, abs=0.6)

    def test_window_wraps_over_new_year(self) -> None:
        days = [date(2021, 12, 30), date(2022, 1, 2), date(2022, 6, 30)]
        y = [10.0, 20.0, 99.0]
        mean, _ = climatology(days, y, [date(2023, 1, 1)], half_window=5, min_obs=2)
        assert mean[0] == pytest.approx(15.0)

    def test_matches_hand_computation(self) -> None:
        days = [date(2022, 3, 1), date(2022, 3, 2), date(2022, 3, 3), date(2022, 9, 1)]
        y = [1.0, 2.0, 6.0, 100.0]
        mean, sd = climatology(days, y, [date(2023, 3, 2)], half_window=3, min_obs=3)
        assert mean[0] == pytest.approx(3.0)
        assert sd[0] == pytest.approx(np.std([1.0, 2.0, 6.0], ddof=1))

    def test_only_training_data_is_read(self) -> None:
        days = _days(date(2022, 1, 1), 400)
        y = np.arange(400, dtype=float)
        target = [date(2023, 2, 1)]
        base = climatology(days[:300], y[:300], target, half_window=20)
        # Values after the cut-off are not passed, so changing them cannot matter.
        y2 = y.copy()
        y2[300:] = -1e6
        again = climatology(days[:300], y2[:300], target, half_window=20)
        assert np.array_equal(base[0], again[0])
        assert np.array_equal(base[1], again[1])

    def test_too_few_observations_raise(self) -> None:
        with pytest.raises(ValueError, match="fewer than"):
            climatology([date(2022, 1, 1)], [1.0], [date(2023, 7, 1)], min_obs=2)


class TestEmos:
    def test_recovers_mean_coefficients_and_constant_variance(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(15.0, 8.0, 20000)
        y = 1.5 + 0.9 * x + rng.normal(0.0, 2.0, x.size)
        fit = fit_emos(x, y)
        assert fit.converged
        assert fit.a == pytest.approx(1.5, abs=0.1)
        assert fit.b == pytest.approx(0.9, abs=0.01)
        assert fit.c == pytest.approx(4.0, abs=0.2)
        assert fit.d == 0.0

    def test_recovers_a_b_c_d_with_spread_predictor(self) -> None:
        rng = np.random.default_rng(3)
        n = 60000
        x = rng.normal(10.0, 5.0, n)
        v = rng.uniform(0.5, 6.0, n)
        a, b, c, d = -1.0, 1.1, 0.8, 0.9
        y = a + b * x + rng.normal(0.0, 1.0, n) * np.sqrt(c + d * v)
        fit = fit_emos(x, y, spread=v)
        assert fit.a == pytest.approx(a, abs=0.1)
        assert fit.b == pytest.approx(b, abs=0.02)
        assert fit.c == pytest.approx(c, abs=0.25)
        assert fit.d == pytest.approx(d, abs=0.1)

    def test_fit_minimises_mean_crps(self) -> None:
        rng = np.random.default_rng(4)
        x = rng.normal(0.0, 3.0, 400)
        y = 0.5 + 1.2 * x + rng.normal(0.0, 1.5, x.size)
        fit = fit_emos(x, y)
        mu, sd = fit.predict(x)
        assert crps_gaussian(mu, sd, y).mean() == pytest.approx(fit.mean_crps)
        for da, db, dc in [(0.05, 0, 0), (0, 0.02, 0), (0, 0, 0.1), (-0.05, -0.02, -0.1)]:
            mu2 = fit.a + da + (fit.b + db) * x
            sd2 = np.sqrt(fit.c + dc)
            assert crps_gaussian(mu2, sd2, y).mean() > fit.mean_crps

    def test_analytic_gradient_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=50)
        v = rng.uniform(1.0, 2.0, 50)
        y = x + rng.normal(size=50)
        theta = np.array([0.2, 0.9, 1.1, 0.7])
        _, grad = _objective(theta, x, y, v)
        numeric = approx_fprime(theta, lambda t: _objective(t, x, y, v)[0], 1e-7)
        assert np.allclose(grad, numeric, atol=1e-5)

    def test_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            fit_emos([1.0] * 5, [1.0] * 5)


def _synthetic_sample(n_days: int = 900, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three cities; NWP = truth + a bias + noise, so EMOS has something to correct."""
    rng = np.random.default_rng(seed)
    days = _days(date(2021, 1, 1), n_days)
    doy = np.array([d.timetuple().tm_yday for d in days])
    t_rows, n_rows = [], []
    for k, city in enumerate(["A", "B", "C"]):
        y = (
            12.0
            + 3 * k
            + 10.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
            + rng.normal(0, 3, n_days)
        )
        x = y + 2.0 + rng.normal(0, 1.0, n_days)
        t_rows.append(pd.DataFrame({"city": city, "date": days, "y": y}))
        n_rows.append(pd.DataFrame({"city": city, "date": days, "nwp": x}))
    return pd.concat(t_rows, ignore_index=True), pd.concat(n_rows, ignore_index=True)


def _obs_rows(truth: pd.DataFrame, qflag: str = "") -> pd.DataFrame:
    frame = truth.rename(columns={"date": "local_date", "y": "tmax_c"}).assign(qflag=qflag)
    return with_known_at(frame)


def _fc_rows(nwp: pd.DataFrame) -> pd.DataFrame:
    """Forecasts published at 00:00 UTC on the target day."""
    frame = nwp.rename(columns={"date": "target_local_date", "nwp": "tmax_c"})
    known = [datetime.combine(d, time(0), UTC) for d in frame["target_local_date"]]
    return frame.assign(known_at_utc=pd.to_datetime(known, utc=True))


def _store(root: Path, truth: pd.DataFrame, nwp: pd.DataFrame) -> Store:
    store = Store(root)
    store.append("observations", _obs_rows(truth))
    store.append("forecasts", _fc_rows(nwp))
    return store


class TestSkill:
    def test_no_fit_day_is_scored_and_window_is_full(self, tmp_path: Path) -> None:
        truth, nwp = _synthetic_sample()
        store = _store(tmp_path, truth, nwp)
        frame = rolling_forecasts(store, window=365, gap=1)
        first = min(frame["date"])
        assert first == date(2021, 1, 1) + timedelta(days=365 + 1)
        assert frame["date"].nunique() == 900 - 366

    def test_forecasts_ignore_data_from_the_target_day_onwards(self, tmp_path: Path) -> None:
        truth, nwp = _synthetic_sample()
        base = rolling_forecasts(_store(tmp_path / "base", truth, nwp))
        cut = date(2023, 3, 1)
        altered = truth.copy()
        altered.loc[altered["date"] >= cut, "y"] += 1000.0
        again = rolling_forecasts(_store(tmp_path / "altered", altered, nwp))
        cols = [c for c in base.columns if c.startswith(("mu_", "sd_"))]
        # Day cut+1 trains on days <= cut-1 (one day of observations is unpublished).
        keep = base["date"] <= cut + timedelta(days=1)
        assert keep.sum() > 0
        pd.testing.assert_frame_equal(base.loc[keep, cols], again.loc[keep, cols])
        late = base["date"] > cut + timedelta(days=2)
        assert not np.allclose(base.loc[late, "mu_emos"], again.loc[late, "mu_emos"])

    def test_emos_beats_biased_raw_and_climatology(self, tmp_path: Path) -> None:
        truth, nwp = _synthetic_sample()
        res = pooled_skill(rolling_forecasts(_store(tmp_path, truth, nwp)), n_boot=200)
        crps = res["pooled_standardised_crps"]
        assert crps["emos"] < crps["raw_nwp"] < crps["climatology"]
        assert res["crpss"]["emos_vs_raw_nwp"] == pytest.approx(1 - crps["emos"] / crps["raw_nwp"])
        assert res["crpss"]["emos_vs_climatology"] > res["crpss"]["emos_vs_raw_nwp"] > 0
        dm = res["dm_test"]
        assert dm["statistic"] < 0 and dm["p_value"] < 0.01
        lo, hi = dm["bootstrap_ci_95_mean_diff"]
        assert lo < dm["mean_diff_emos_minus_raw"] < hi < 0
        hlo, hhi = dm["hac_ci_95_mean_diff"]
        assert hlo < dm["mean_diff_emos_minus_raw"] < hhi < 0

    def test_hac_interval_matches_the_dm_test(self) -> None:
        # The interval excludes zero exactly when the HLN-corrected DM test rejects at 5%.
        n, v = 718, 4.0
        stat_threshold = float(stats.t.ppf(0.975, df=n - 1))
        se = float(np.sqrt(v / n) / hln_factor(n))
        for mean in (-1.01 * stat_threshold * se, -0.99 * stat_threshold * se):
            _, hi, se_out = hac_interval(mean, v, n)
            assert se_out == pytest.approx(se)
            assert (hi < 0.0) == (abs(mean / se) > stat_threshold)

    def test_unconverged_fit_fails_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        truth, nwp = _synthetic_sample()
        store = _store(tmp_path, truth, nwp)

        def failing_fit(x: object, y: object) -> EmosFit:
            return EmosFit(a=0.0, b=1.0, c=1.0, d=0.0, mean_crps=1.0, converged=False)

        monkeypatch.setattr(skill_mod, "fit_emos", failing_fit)
        with pytest.raises(RuntimeError, match="did not converge"):
            rolling_forecasts(store)

    def test_lag_rule(self) -> None:
        assert newey_west_lags(100) == 4
        assert newey_west_lags(718) == 6
        assert newey_west_lags(3000) == 8

    def test_pooling_uses_only_dates_present_in_every_city(self, tmp_path: Path) -> None:
        truth, nwp = _synthetic_sample()
        frame = rolling_forecasts(_store(tmp_path, truth, nwp))
        frame = frame.drop(
            frame[(frame["city"] == "B") & (frame["date"] == date(2022, 6, 1))].index
        )
        res = pooled_skill(frame, n_boot=50)
        assert res["sample"]["n_scored_dates"] == frame["date"].nunique() - 1

    def test_quality_flagged_truth_is_dropped(self, tmp_path: Path) -> None:
        days = [date(2022, 1, 1), date(2022, 1, 2), date(2022, 1, 3)]
        truth = pd.DataFrame({"city": "A", "date": days, "y": [1.0, 2.0, 3.0]})
        store = Store(tmp_path)
        store.append("observations", _obs_rows(truth))
        # A later revision flags one day: the earlier unflagged value must not come back.
        store.append("observations", _obs_rows(truth.iloc[[1]], qflag="I"))
        assert list(read_scoring_truth(store)["date"]) == [days[0], days[2]]

    def test_committed_sample_run_is_reproducible(self, tmp_path: Path) -> None:
        root = Path(__file__).resolve().parents[1]
        first = run(root / "data" / "sample", tmp_path / "a.json", n_boot=100)
        run(root / "data" / "sample", tmp_path / "b.json", n_boot=100)
        assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()
        assert json.loads((tmp_path / "a.json").read_text()) == first
        assert first["sample"]["cities"] == ["Chicago", "London", "New York"]
        assert first["dm_test"]["newey_west_lags"] == newey_west_lags(first["dm_test"]["n_dates"])
        reference = json.loads((root / "reports" / "golden_metrics.json").read_text())["metrics"]
        for spec in golden.specs():
            if spec.source != "skill":
                continue
            value = first
            for key in spec.path:
                value = value[key]
            assert value == pytest.approx(reference[spec.name]["value"], abs=spec.atol), spec.name


FORECAST_COLUMNS = ["nwp", "mu_climatology", "sd_climatology", "mu_raw_nwp", "sd_raw_nwp"]
FORECAST_COLUMNS += ["mu_emos", "sd_emos"]
WILD = 1000.0
SECOND = timedelta(seconds=1)


class TestAsOfReads:
    """The study may only use a row that was known at the target day's decision time."""

    START = date(2021, 1, 1)

    def test_decision_time_is_when_the_first_forecast_version_became_known(
        self, tmp_path: Path
    ) -> None:
        day = date(2024, 1, 15)
        first = _fc_rows(pd.DataFrame({"city": ["A"], "date": [day], "nwp": [1.0]}))
        later = first.assign(known_at_utc=first["known_at_utc"] + timedelta(hours=9), tmax_c=2.0)
        store = Store(tmp_path)
        store.append("forecasts", later)
        store.append("forecasts", first)
        times = read_decision_times(store)
        assert times.to_dict("records") == [
            {"city": "A", "target": day, "decision_time": first["known_at_utc"].iloc[0]}
        ]

    def _run(self, root: Path, extra: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
        truth, nwp = _synthetic_sample(n_days=130)
        store = _store(root, truth, nwp)
        for table, batch in (extra or {}).items():
            store.append(table, batch)
        frame = rolling_forecasts(store, window=60, half_window=40, min_train=40)
        return frame[frame["city"] == "A"].set_index("date")

    def _decision(self, day: date) -> datetime:
        return datetime.combine(day, time(0), UTC)  # when _fc_rows publishes day's forecast

    def test_injected_future_forecast_revision_is_invisible(self, tmp_path: Path) -> None:
        base = self._run(tmp_path / "base")
        last = max(base.index)
        revision = _fc_rows(pd.DataFrame({"city": ["A"], "date": [last], "nwp": [WILD]}))

        late = revision.assign(known_at_utc=pd.Timestamp(self._decision(last) + SECOND))
        after = self._run(tmp_path / "late", {"forecasts": late})
        pd.testing.assert_frame_equal(after[FORECAST_COLUMNS], base[FORECAST_COLUMNS])

        # Known by the decision time (the boundary is inclusive), so the later version wins.
        early = revision.assign(known_at_utc=pd.Timestamp(self._decision(last)))
        before = self._run(tmp_path / "early", {"forecasts": early})
        assert before.loc[last, "nwp"] == WILD
        assert before.loc[last, "mu_raw_nwp"] == WILD

    def test_injected_future_observation_revision_is_invisible(self, tmp_path: Path) -> None:
        base = self._run(tmp_path / "base")
        # A day that is never scored (inside the first window), so only fitting can see it.
        day = self.START + timedelta(days=30)
        cut = self.START + timedelta(days=75)
        assert day < min(base.index) < cut < max(base.index)
        revision = _obs_rows(pd.DataFrame({"city": ["A"], "date": [day], "y": [WILD]}))
        upto, later = base.index <= cut, (base.index > cut) & (base.index <= day + timedelta(61))
        assert upto.sum() > 5 and later.sum() > 5

        late = revision.assign(known_at_utc=pd.Timestamp(self._decision(cut) + SECOND))
        after = self._run(tmp_path / "late", {"observations": late})
        pd.testing.assert_frame_equal(
            after.loc[upto, FORECAST_COLUMNS], base.loc[upto, FORECAST_COLUMNS]
        )
        assert (after.loc[later, "sd_raw_nwp"] != base.loc[later, "sd_raw_nwp"]).all()

        first_scored = self._decision(min(base.index))
        early = revision.assign(known_at_utc=pd.Timestamp(first_scored - SECOND))
        before = self._run(tmp_path / "early", {"observations": early})
        assert (before.loc[upto, "sd_raw_nwp"] != base.loc[upto, "sd_raw_nwp"]).all()
