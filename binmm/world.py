"""The data-generating process, used to test the pricer against a known truth."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .contracts import ALPHA, BETA, RATE, clamp

RATE_GRID = 0.25


@dataclass(frozen=True)
class FirmParams:
    drift: float
    rate_beta: float
    sector_beta: float
    idio_vol: float


@dataclass(frozen=True)
class WorldParams:
    alpha: FirmParams
    beta: FirmParams
    sector_vol: float
    rate_up: float
    rate_down: float
    reversion: float
    rate_target: float = 2.0
    rate_step: float = RATE_GRID

    def __post_init__(self) -> None:
        if self.rate_up <= 0 or self.rate_down <= 0:
            raise ValueError("rate transition probabilities must be positive")
        if self.rate_up + self.rate_down > 1:
            raise ValueError("rate transition probabilities must not exceed 1")
        if not (0.0 <= self.reversion <= 1.0):
            raise ValueError("reversion must lie in [0, 1]")

    def firm(self, asset: int) -> FirmParams:
        return self.alpha if asset == ALPHA else self.beta

    def rate_probabilities(self, rate: float) -> tuple[float, float]:
        """P(up), P(down) at the current level."""
        tilt = self.reversion * (self.rate_target - rate)
        up = clamp(self.rate_up + tilt, 0.0, 1.0)
        down = clamp(self.rate_down - tilt, 0.0, 1.0 - up)
        return up, down

    def next_rate(self, rate: float, steps: int) -> float:
        return max(round(rate + steps * self.rate_step, 2), 0.0)

    def advance(self, values: dict[int, float], rng: random.Random) -> dict[int, float]:
        rate = values[RATE]
        up, down = self.rate_probabilities(rate)
        draw = rng.random()
        if draw < up:
            new_rate = self.next_rate(rate, 1)
        elif draw < up + down:
            new_rate = self.next_rate(rate, -1)
        else:
            new_rate = rate

        d_rate = round(new_rate - rate, 2)
        sector = rng.gauss(0.0, self.sector_vol)

        out = {RATE: new_rate}
        for asset in (ALPHA, BETA):
            firm = self.firm(asset)
            log_return = (
                firm.drift
                + firm.rate_beta * d_rate
                + firm.sector_beta * sector
                + rng.gauss(0.0, firm.idio_vol)
            )
            out[asset] = round(values[asset] * math.exp(log_return), 2)
        return out


def simulate(
    params: WorldParams,
    start: dict[int, float],
    days: int,
    rng: random.Random,
) -> dict[int, list[float]]:
    """Return a price history of ``days`` observations including the start."""
    values = dict(start)
    history: dict[int, list[float]] = {k: [v] for k, v in values.items()}
    for _ in range(days - 1):
        values = params.advance(values, rng)
        for asset, value in values.items():
            history[asset].append(value)
    return history


def random_params(rng: random.Random) -> WorldParams:
    """A plausible random world, for property-based testing."""
    return WorldParams(
        alpha=FirmParams(
            drift=rng.uniform(-0.004, 0.008),
            rate_beta=rng.uniform(-0.20, 0.05),
            sector_beta=rng.uniform(0.4, 1.6),
            idio_vol=rng.uniform(0.005, 0.04),
        ),
        beta=FirmParams(
            drift=rng.uniform(-0.004, 0.008),
            rate_beta=rng.uniform(-0.20, 0.05),
            sector_beta=rng.uniform(0.4, 1.6),
            idio_vol=rng.uniform(0.005, 0.04),
        ),
        sector_vol=rng.uniform(0.004, 0.03),
        rate_up=rng.uniform(0.05, 0.30),
        rate_down=rng.uniform(0.05, 0.30),
        reversion=rng.uniform(0.0, 0.25),
    )
