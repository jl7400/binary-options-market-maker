"""Recovers the pricing model from observed price history."""

from __future__ import annotations

import math

from .contracts import ALPHA, BETA, RATE, clamp
from .pricing import DEFAULT_FIRM, DEFAULT_RATE, FirmModel, PricingModel, RateModel
from .world import RATE_GRID


def ols(xs: list[float], ys: list[float]) -> tuple[float, float, list[float], float]:
    """Return (intercept, slope, residuals, standard error of the intercept)."""
    n = len(ys)
    if n == 0:
        return 0.0, 0.0, [], 0.0
    mean_y = sum(ys) / n
    if n < 3:
        return mean_y, 0.0, [y - mean_y for y in ys], 0.0

    mean_x = sum(xs) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 1e-15 else 0.0
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    resid_var = sum(r * r for r in residuals) / max(n - 2, 1)
    leverage = 1.0 / n + (mean_x * mean_x / sxx if sxx > 1e-15 else 0.0)
    return intercept, slope, residuals, math.sqrt(max(resid_var * leverage, 0.0))


class Estimator:
    """Fits a :class:`PricingModel`, and reports how uncertain the fit is."""

    def __init__(self) -> None:
        self.model: PricingModel = PricingModel(
            rate=DEFAULT_RATE, firms={ALPHA: DEFAULT_FIRM, BETA: DEFAULT_FIRM}, covariance=0.0
        )
        self.drift_errors: dict[int, float] = {}
        self.rate_error: float = 0.05
        self.vol_error: float = 0.5
        self.observations: int = 0

    def fit(self, history: dict[int, list[float]]) -> PricingModel:
        rates = list(history.get(RATE, ()))
        rate_model = self._fit_rate(rates)

        series = {a: list(history.get(a, ())) for a in (ALPHA, BETA)}
        n = min([len(rates)] + [len(s) for s in series.values()] or [0])

        d_rate: list[float] = []
        returns: dict[int, list[float]] = {ALPHA: [], BETA: []}
        for i in range(1, n):
            if any(series[a][i - 1] <= 0 or series[a][i] <= 0 for a in (ALPHA, BETA)):
                continue
            d_rate.append(round(rates[i] - rates[i - 1], 4))
            for a in (ALPHA, BETA):
                returns[a].append(math.log(series[a][i] / series[a][i - 1]))

        firms: dict[int, FirmModel] = {}
        residuals: dict[int, list[float]] = {}
        for asset in (ALPHA, BETA):
            ys = returns[asset]
            if len(ys) < 5:
                firms[asset] = DEFAULT_FIRM
                residuals[asset] = []
                self.drift_errors[asset] = 0.005
                continue
            drift, rate_beta, resid, se = ols(d_rate, ys)
            variance = sum(r * r for r in resid) / max(len(resid) - 2, 1)
            # Positive-part James-Stein shrinkage.  Drift is the noisiest input
            # and the one prices are most sensitive to over multi-day horizons;
            # this trades a little bias for a large variance reduction when the
            # sample is thin, and does essentially nothing once the estimate is
            # many standard errors from zero.
            if abs(drift) > 1e-15:
                drift *= max(0.0, 1.0 - (se * se) / (drift * drift))
            firms[asset] = FirmModel(drift, rate_beta, max(variance, 1e-12))
            residuals[asset] = resid
            self.drift_errors[asset] = se

        cov = 0.0
        left, right = residuals.get(ALPHA, []), residuals.get(BETA, [])
        if len(left) == len(right) >= 5:
            cov = sum(a * b for a, b in zip(left, right)) / max(len(left) - 2, 1)
        bound = 0.999 * math.sqrt(max(firms[ALPHA].variance * firms[BETA].variance, 0.0))
        cov = clamp(cov, -bound, bound)

        self.observations = max(len(returns[ALPHA]), 1)
        self.vol_error = min(0.5, math.sqrt(2.0 / max(self.observations, 4)))
        self.model = PricingModel(rate=rate_model, firms=firms, covariance=cov)
        return self.model

    def _fit_rate(self, rates: list[float]) -> RateModel:
        if len(rates) < 6:
            self.rate_error = 0.08
            return DEFAULT_RATE

        diffs = [round(rates[i] - rates[i - 1], 4) for i in range(1, len(rates))]
        moves = [abs(d) for d in diffs if abs(d) > 1e-9]
        step = round(min(moves), 2) if moves else RATE_GRID
        if step <= 0:
            step = RATE_GRID

        lagged = [rates[i - 1] for i in range(1, len(rates))]
        ups = [1.0 if d > 1e-9 else 0.0 for d in diffs]
        downs = [1.0 if d < -1e-9 else 0.0 for d in diffs]

        _, up_slope, _, _ = ols(lagged, ups)
        _, down_slope, _, _ = ols(lagged, downs)
        # Both regressions estimate the same tilt with opposite sign; average.
        reversion = clamp((down_slope - up_slope) / 2.0, 0.0, 1.0)

        n = len(diffs)
        mean_rate = sum(lagged) / n
        mean_up, mean_down = sum(ups) / n, sum(downs) / n
        # A one-sided rate event depends on ONE of these proportions, not both.
        # Summing the two standard errors triples implied uncertainty and, in an
        # earlier version, produced 50-cent-wide markets on one-day rate options.
        self.rate_error = max(
            math.sqrt(max(mean_up * (1 - mean_up), 1e-6) / n),
            math.sqrt(max(mean_down * (1 - mean_down), 1e-6) / n),
        )

        return RateModel(
            step=step,
            up_intercept=mean_up + reversion * mean_rate,
            up_slope=-reversion,
            down_intercept=mean_down - reversion * mean_rate,
            down_slope=reversion,
        )
