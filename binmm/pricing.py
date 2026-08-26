"""Closed-form pricing for binary options on a rate and two correlated firms."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

from .contracts import ALPHA, BETA, RATE, Leg, BinaryContract, clamp, normal_cdf
from .world import WorldParams

MAX_DP_STEPS = 120
MAX_RATE_STATES = 512


def _gauss_hermite(half_range: float = 5.0, count: int = 65) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Trapezoidal nodes against a standard normal."""
    step = (2.0 * half_range) / (count - 1)
    nodes = tuple(-half_range + i * step for i in range(count))
    raw = tuple(math.exp(-0.5 * z * z) for z in nodes)
    total = sum(raw)
    return nodes, tuple(w / total for w in raw)


_NODES, _WEIGHTS = _gauss_hermite()


@dataclass(frozen=True)
class RateModel:
    """P(up|r) = up_intercept + up_slope*r, and likewise for down."""

    step: float
    up_intercept: float
    up_slope: float
    down_intercept: float
    down_slope: float

    def probabilities(self, rate: float) -> tuple[float, float]:
        up = clamp(self.up_intercept + self.up_slope * rate, 0.0, 1.0)
        down = clamp(self.down_intercept + self.down_slope * rate, 0.0, 1.0 - up)
        return up, down


@dataclass(frozen=True)
class FirmModel:
    drift: float
    rate_beta: float
    variance: float  # per-day variance of the sector + idiosyncratic residual


@dataclass(frozen=True, eq=False)
class PricingModel:
    """Everything the pricer needs -- and nothing it doesn't."""

    rate: RateModel
    firms: dict[int, FirmModel]
    covariance: float

    @staticmethod
    def from_world(params: WorldParams) -> "PricingModel":
        sector_var = params.sector_vol ** 2
        firms = {}
        for asset in (ALPHA, BETA):
            f = params.firm(asset)
            firms[asset] = FirmModel(
                drift=f.drift,
                rate_beta=f.rate_beta,
                variance=f.sector_beta ** 2 * sector_var + f.idio_vol ** 2,
            )
        return PricingModel(
            rate=RateModel(
                step=params.rate_step,
                up_intercept=params.rate_up + params.reversion * params.rate_target,
                up_slope=-params.reversion,
                down_intercept=params.rate_down - params.reversion * params.rate_target,
                down_slope=params.reversion,
            ),
            firms=firms,
            covariance=params.alpha.sector_beta * params.beta.sector_beta * sector_var,
        )


DEFAULT_FIRM = FirmModel(drift=0.0, rate_beta=0.0, variance=0.02 ** 2)
DEFAULT_RATE = RateModel(
    step=0.25, up_intercept=0.35, up_slope=-0.1, down_intercept=-0.05, down_slope=0.1
)


def default_model() -> PricingModel:
    return PricingModel(
        rate=DEFAULT_RATE,
        firms={ALPHA: DEFAULT_FIRM, BETA: DEFAULT_FIRM},
        covariance=0.0,
    )


def lognormal_exceedance(weight: float, mu: float, sigma: float, threshold: float) -> float:
    """P(weight * exp(X) >= threshold) for X ~ N(mu, sigma^2)."""
    if weight > 0.0:
        if threshold <= 0.0:
            return 1.0
        boundary = math.log(threshold / weight)
        if sigma <= 1e-12:
            return 1.0 if mu >= boundary else 0.0
        return normal_cdf((mu - boundary) / sigma)

    ratio = threshold / weight  # dividing by a negative flips the inequality
    if ratio <= 0.0:
        return 0.0
    boundary = math.log(ratio)
    if sigma <= 1e-12:
        return 1.0 if mu <= boundary else 0.0
    return normal_cdf((boundary - mu) / sigma)


class Pricer:
    """Prices contracts under a ``PricingModel``, caching within a market state."""

    def __init__(self) -> None:
        self._rate_cache: dict[tuple, dict[float, float]] = {}

    def clear(self) -> None:
        if len(self._rate_cache) > 4096:
            self._rate_cache.clear()

    def rate_distribution(self, model: RateModel, rate_now: float, days: int) -> dict[float, float]:
        """Exact terminal distribution of the rate by forward DP."""
        start = round(rate_now, 2)
        key = (model, start, days)
        hit = self._rate_cache.get(key)
        if hit is not None:
            return hit

        dist: dict[float, float] = {start: 1.0}
        for _ in range(days):
            nxt: dict[float, float] = defaultdict(float)
            for level, prob in dist.items():
                up, down = model.probabilities(level)
                stay = 1.0 - up - down
                if up > 1e-14:
                    nxt[max(round(level + model.step, 2), 0.0)] += prob * up
                if down > 1e-14:
                    nxt[max(round(level - model.step, 2), 0.0)] += prob * down
                if stay > 1e-14:
                    nxt[level] += prob * stay
            dist = dict(nxt)
            if len(dist) > MAX_RATE_STATES:
                break

        self._rate_cache[key] = dist
        return dist

    def price(
        self,
        model: PricingModel,
        contract: BinaryContract,
        values: dict[int, float],
    ) -> float:
        days = contract.days_to_expiry
        if days <= 0:
            try:
                return contract.payoff(values)
            except KeyError:
                return 0.5
        days = min(days, MAX_DP_STEPS)

        rate_legs = [leg for leg in contract.legs if leg.asset == RATE]
        firm_legs = [leg for leg in contract.legs if leg.asset != RATE]
        rate_now = values.get(RATE, 2.0)

        needs_rate = bool(rate_legs) or any(
            abs(model.firms.get(leg.asset, DEFAULT_FIRM).rate_beta) > 1e-12 for leg in firm_legs
        )
        dist = (
            self.rate_distribution(model.rate, rate_now, days)
            if needs_rate
            else {round(rate_now, 2): 1.0}
        )

        if not firm_legs:
            weight = rate_legs[0].weight
            return clamp(
                sum(p for level, p in dist.items() if weight * level + 1e-9 >= contract.strike),
                0.0,
                1.0,
            )

        total = 0.0
        for level, prob in dist.items():
            if prob <= 1e-15:
                continue
            residual = contract.strike - sum(leg.weight * level for leg in rate_legs)
            total += prob * self._conditional(
                model, firm_legs, values, level, rate_now, days, residual
            )
        return clamp(total, 0.0, 1.0)

    def _conditional(
        self,
        model: PricingModel,
        legs: list[Leg],
        values: dict[int, float],
        terminal_rate: float,
        initial_rate: float,
        days: int,
        strike: float,
    ) -> float:
        mus: list[float] = []
        variances: list[float] = []
        weights: list[float] = []
        for leg in legs:
            firm = model.firms.get(leg.asset, DEFAULT_FIRM)
            value = max(values.get(leg.asset, 1.0), 1e-12)
            mus.append(
                math.log(value)
                + days * firm.drift
                + firm.rate_beta * (terminal_rate - initial_rate)
            )
            variances.append(max(days * firm.variance, 0.0))
            weights.append(leg.weight)

        if len(legs) == 1:
            return lognormal_exceedance(weights[0], mus[0], math.sqrt(variances[0]), strike)

        if len(legs) != 2:  # not produced by this market; degrade rather than fail
            mean = sum(w * math.exp(m + 0.5 * v) for w, m, v in zip(weights, mus, variances))
            var = sum(
                (w * math.exp(m + 0.5 * v)) ** 2 * (math.exp(v) - 1.0)
                for w, m, v in zip(weights, mus, variances)
            )
            sd = math.sqrt(max(var, 0.0))
            if sd <= 1e-12:
                return 1.0 if mean >= strike else 0.0
            return normal_cdf((mean - strike) / sd)

        cov = 0.0
        if {leg.asset for leg in legs} == {ALPHA, BETA}:
            cov = days * model.covariance
        sd0, sd1 = math.sqrt(variances[0]), math.sqrt(variances[1])

        # Strike zero: the difference of logs is itself normal, so this is exact.
        if abs(strike) <= 1e-9:
            if weights[0] > 0.0 and weights[1] > 0.0:
                return 1.0
            if weights[0] < 0.0 and weights[1] < 0.0:
                return 0.0
            d_mu = mus[0] - mus[1]
            d_sd = math.sqrt(max(variances[0] + variances[1] - 2.0 * cov, 0.0))
            boundary = math.log(abs(weights[1]) / abs(weights[0]))
            if weights[0] > 0.0:
                if d_sd <= 1e-12:
                    return 1.0 if d_mu >= boundary else 0.0
                return normal_cdf((d_mu - boundary) / d_sd)
            if d_sd <= 1e-12:
                return 1.0 if d_mu <= boundary else 0.0
            return normal_cdf((boundary - d_mu) / d_sd)

        # General spread: integrate out leg one, solve leg zero analytically.
        rho = 0.0 if sd0 <= 1e-12 or sd1 <= 1e-12 else clamp(cov / (sd0 * sd1), -0.999999, 0.999999)
        cond_sd = sd0 * math.sqrt(max(1.0 - rho * rho, 0.0))
        total = 0.0
        for z, w in zip(_NODES, _WEIGHTS):
            log_v1 = min(mus[1] + sd1 * z, 700.0)
            residual = strike - weights[1] * math.exp(log_v1)
            total += w * lognormal_exceedance(
                weights[0], mus[0] + rho * sd0 * z, cond_sd, residual
            )
        return clamp(total, 0.0, 1.0)


def perturbed_models(
    model: PricingModel,
    drift_errors: dict[int, float],
    rate_error: float,
    vol_error: float,
) -> list[PricingModel]:
    """Corner perturbations used as a cheap proxy for parameter uncertainty."""
    out: list[PricingModel] = []
    for sa, sb, sr in ((1, 1, 1), (-1, -1, -1), (1, -1, 1), (-1, 1, -1)):
        firms = {}
        for asset, sign in ((ALPHA, sa), (BETA, sb)):
            f = model.firms.get(asset, DEFAULT_FIRM)
            firms[asset] = replace(f, drift=f.drift + sign * drift_errors.get(asset, 0.002))
        out.append(
            PricingModel(
                rate=replace(
                    model.rate,
                    up_intercept=model.rate.up_intercept + sr * rate_error,
                    down_intercept=model.rate.down_intercept - sr * rate_error,
                ),
                firms=firms,
                covariance=model.covariance,
            )
        )
    for scale in (1.0 + vol_error, 1.0 - vol_error):
        out.append(
            PricingModel(
                rate=model.rate,
                firms={a: replace(f, variance=f.variance * scale) for a, f in model.firms.items()},
                covariance=model.covariance * scale,
            )
        )
    return out
