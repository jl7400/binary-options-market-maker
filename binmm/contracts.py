"""Contract, quote and order types, plus margin arithmetic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

RATE = 1
ALPHA = 2
BETA = 3

NAMES: dict[int, str] = {RATE: "RATE", ALPHA: "ALPHA", BETA: "BETA"}


@dataclass(frozen=True)
class Leg:
    """One term of a contract's observable: ``weight * value[asset]``."""

    asset: int
    weight: float

    def __post_init__(self) -> None:
        if self.weight == 0.0:
            raise ValueError("leg weight must be non-zero")


@dataclass(frozen=True)
class BinaryContract:
    """Pays 1.0 if ``sum(weight * value)`` reaches ``strike`` at expiry, else 0.0."""

    legs: tuple[Leg, ...]
    strike: float
    days_to_expiry: int
    contract_id: int = 0

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("contract needs at least one leg")
        if self.days_to_expiry < 0:
            raise ValueError("days to expiry must be non-negative")
        if len({leg.asset for leg in self.legs}) != len(self.legs):
            raise ValueError("legs must reference distinct assets")

    @property
    def key(self) -> tuple[tuple[Leg, ...], float, int]:
        """Identity for caching: two contracts with the same key have the same price."""
        return (self.legs, self.strike, self.days_to_expiry)

    def observable(self, values: Mapping[int, float]) -> float:
        return sum(leg.weight * values[leg.asset] for leg in self.legs)

    def payoff(self, values: Mapping[int, float]) -> float:
        return 1.0 if self.observable(values) >= self.strike else 0.0

    def age_one_day(self) -> "BinaryContract":
        if self.days_to_expiry == 0:
            return self
        return BinaryContract(
            self.legs, self.strike, self.days_to_expiry - 1, self.contract_id
        )

    def __str__(self) -> str:
        parts: list[str] = []
        for i, leg in enumerate(self.legs):
            name = NAMES.get(leg.asset, str(leg.asset))
            mag = "" if abs(leg.weight) == 1 else f"{abs(leg.weight):g}*"
            if i == 0:
                sign = "-" if leg.weight < 0 else ""
            else:
                sign = " - " if leg.weight < 0 else " + "
            parts.append(f"{sign}{mag}{name}")
        return f"({self.days_to_expiry}d {''.join(parts)} >= {self.strike:g})"


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Quote:
    """A two-sided market. Prices are probabilities, so they live in [0, 1]."""

    bid: float
    bid_size: int
    ask: float
    ask_size: int

    def __post_init__(self) -> None:
        if self.bid_size <= 0 or self.ask_size <= 0:
            raise ValueError("quote sizes must be positive")
        if not (0.0 <= self.bid <= 1.0 and 0.0 <= self.ask <= 1.0):
            raise ValueError("quote prices must lie in [0, 1]")
        if self.bid >= self.ask:
            raise ValueError("bid must be strictly below ask")
        for price in (self.bid, self.ask):
            if abs(round(price * 100) - price * 100) > 1e-6:
                raise ValueError("quote prices must be whole pennies")

    @staticmethod
    def from_cents(bid_cents: int, bid_size: int, ask_cents: int, ask_size: int) -> "Quote":
        return Quote(bid_cents / 100.0, bid_size, ask_cents / 100.0, ask_size)

    @property
    def width(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class FillOrKill:
    """An order shown in full. Take it at its price or ignore it."""

    contract_id: int
    side: Side  # the *sender's* side; the maker takes the other one
    price: float
    size: int
    counterparty: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= self.price <= 1.0):
            raise ValueError("order price must lie in [0, 1]")
        if self.size <= 0:
            raise ValueError("order size must be positive")


def max_loss(size: int, price: float) -> float:
    """Capital a trade reserves under max-loss margin."""
    if size > 0:
        return size * price
    return -size * (1.0 - price)


def expiry_credit(size: int, payoff: float) -> float:
    """Margin refunded when a position settles. Never negative."""
    if size > 0:
        return size * payoff
    return -size * (1.0 - payoff)


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))
