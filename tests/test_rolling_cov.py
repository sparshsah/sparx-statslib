"""Regression tests for the estimation sample in issue #3."""

import unittest

import numpy as np
import pandas as pd

from foggy_statslib.stats.est.tsa import _get_est_cov, _get_est_std


class TestRollingCovariance(unittest.TestCase):
    def test_history_outside_the_window_does_not_affect_variance(self):
        for first in (0, 100):
            x = pd.Series([first, 1., 2., 3., 4.])
            var = _get_est_cov(x, x, est_window_kind="rolling", est_horizon=4, smoothing_horizon=1)
            self.assertAlmostEqual(var.iloc[-1], 5 / 3)
            # With default smoothing the two deviations are +/- sqrt(3) / 2.
            std = _get_est_std(x, est_window_kind="rolling", est_horizon=4)
            self.assertAlmostEqual(std.iloc[-1], np.sqrt(1.5))

    def test_unsmoothed_covariance_matches_pandas(self):
        index = pd.date_range("2020-01-01", periods=7)
        a = pd.Series([1., 100., np.nan, 3., -2., 7., 0.], index=index)
        b = pd.Series([4., np.nan, 200., 8., 1., 0., -4.], index=index)
        for degree in (0, 1):
            actual = _get_est_cov(
                a, b, est_window_kind="rolling", est_horizon=4, est_min_frac=0.5,
                smoothing_horizon=1, bessel_degree=degree
            )
            expected = a.rolling(4, min_periods=2).cov(b, ddof=degree)
            pd.testing.assert_series_equal(actual, expected)

    def test_each_smoothed_estimate_matches_its_own_full_sample(self):
        a = pd.Series([30., 1., 4., 3., 5., 9., 2.])
        b = pd.Series([0., -1., 8., 7., 3., 2., 6.])
        for kind in ("arith_mean", "arith_median", None):
            actual = _get_est_cov(a, b, de_avg_kind=kind, est_window_kind="rolling", est_horizon=5)
            self.assertTrue(actual.iloc[:4].isna().all())
            for end in range(5, len(a) + 1):
                window = slice(end - 5, end)
                expected = _get_est_cov(a.iloc[window], b.iloc[window], de_avg_kind=kind)
                self.assertAlmostEqual(actual.iloc[end - 1], expected)

    def test_insufficient_smoothed_pairs(self):
        x = pd.Series([1., 2., 3., 4.])
        # A three-point window yields just one three-point average.
        var = _get_est_cov(x, x, est_window_kind="rolling", est_horizon=3)
        self.assertTrue(var.isna().all())

    def test_smoothing_does_not_bridge_a_gap(self):
        x = pd.Series([1., 2., np.nan, 3., 4.])
        var = _get_est_cov(x, x, est_window_kind="rolling", est_horizon=5, est_min_frac=0.8)
        self.assertTrue(var.isna().all())

    def test_center_before_smoothing_large_values(self):
        x = pd.Series([0., 2., 4., 6., 10.]) + 1e16
        actual = _get_est_cov(x, x, est_window_kind="rolling", est_horizon=5)
        self.assertAlmostEqual(actual.iloc[-1], _get_est_cov(x, x))
