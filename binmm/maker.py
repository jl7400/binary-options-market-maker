"""A binary options market maker."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from .contracts import (
    BinaryContract,
    FillOrKill,
    Quote,
    Side,
    clamp,
    expiry_credit,
    max_loss,
)
from .estimation import Estimator
from .pricing import Pricer, PricingModel, perturbed_models


class MarketMaker:
    # --- quoting ---------------------------------------------------------
    BASE_EDGE = 0.02
    UNCERTAINTY_MULT = 0.70
    MIN_EDGE = 0.004
    MAX_EDGE = 0.10
    UTILISATION_EDGE = 0.04
    INVENTORY_SKEW = 0.05

    # --- adverse-flow response -------------------------------------------
    TOXIC_EDGE_GAIN = 1.50
    TOXIC_EDGE_CAP = 0.09
    TOXIC_SIZE_GAIN = 5.00
    TOXIC_SIZE_FLOOR = 0.25

    # --- capital ---------------------------------------------------------
    RESERVE_FRACTION = 0.12
    SIZE_CAP_MULTIPLE = 60.0
    RISKLESS_SIZE_MULTIPLE = 6.0
    POSITION_LIMIT_MULTIPLE = 4.0
    FOK_MARGIN_FRACTION = 0.30
    FOK_RETURN_ON_MARGIN = 0.20

    def __init__(self, cash: float, name: str = "MarketMaker") -> None:
        self.name = name
        self.cash = float(cash)
        self._initial_cash = max(float(cash), 1.0)
        self._balance = float(cash)

        self._estimator = Estimator()
        self._pricer = Pricer()
        self._model: PricingModel = self._estimator.model
        self._perturbed: list[PricingModel] = []
        self._rebuild_perturbations()

        self._values: dict[int, float] = {}
        self._live: list[BinaryContract] = []
        self._history: dict[int, list[float]] = {}
        self._day = 0

        self._theo_cache: dict[tuple, float] = {}
        self._uncertainty_cache: dict[tuple, float] = {}

        self._open: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self._contracts: dict[int, BinaryContract] = {}
        self._position: dict[int, int] = defaultdict(int)
        self._riskless: dict[int, int] = defaultdict(int)

        self._realised_pnl = 0.0
        self._realised_volume = 0.0

        self._reserve = self.RESERVE_FRACTION * self._initial_cash
        self._max_quote = max(4, min(20000, int(round(self.SIZE_CAP_MULTIPLE * self._initial_cash))))
        self._position_limit = max(
            10, min(3000, int(round(self.POSITION_LIMIT_MULTIPLE * self._initial_cash)))
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def warm_up(self, history: dict[int, list[float]]) -> None:
        self._history = {a: list(s) for a, s in history.items()}
        self._model = self._estimator.fit(self._history)
        self._rebuild_perturbations()
        self._clear_caches()

    def observe(self, values: dict[int, float], live: Iterable[BinaryContract]) -> None:
        """Called once per day with the new market state."""
        previous = dict(self._values)
        self._values = dict(values)
        self._live = list(live)
        self._clear_caches()
        self._pricer.clear()

        for contract in self._live:
            self._contracts[contract.contract_id] = contract

        self._settle(previous)
        self._day += 1

        for asset, series in self._history.items():
            if asset in self._values:
                series.append(self._values[asset])
                if len(series) > 5000:
                    del series[0]
        if self._day % 2 == 0 and self._history:
            self._model = self._estimator.fit(self._history)
            self._rebuild_perturbations()
            self._clear_caches()

    def on_fill(self, contract: BinaryContract, price: float, size: int) -> None:
        """Signed size: positive is a buy, negative a sell."""
        if size == 0:
            return
        self._contracts.setdefault(contract.contract_id, contract)
        self._open[contract.contract_id].append((size, price))
        self._position[contract.contract_id] += size
        if (size > 0 and price <= 1e-9) or (size < 0 and price >= 1.0 - 1e-9):
            self._riskless[contract.contract_id] += size
        self._balance -= max_loss(size, price)
        self.cash = self._balance

    # ------------------------------------------------------------------ #
    # Pricing
    # ------------------------------------------------------------------ #

    def theo(self, contract: BinaryContract) -> float:
        cached = self._theo_cache.get(contract.key)
        if cached is not None:
            return cached
        value = self._pricer.price(self._model, contract, self._values)
        self._theo_cache[contract.key] = value
        return value

    def theo_from_params(self, model: PricingModel, contract: BinaryContract) -> float:
        """Price under a supplied model -- used to score the pricer against truth."""
        return self._pricer.price(model, contract, self._values)

    def uncertainty(self, contract: BinaryContract) -> float:
        cached = self._uncertainty_cache.get(contract.key)
        if cached is not None:
            return cached
        prices = [self.theo(contract)]
        for model in self._perturbed:
            prices.append(self._pricer.price(model, contract, self._values))
        spread = min((max(prices) - min(prices)) / 2.0, 0.20)
        self._uncertainty_cache[contract.key] = spread
        return spread

    # ------------------------------------------------------------------ #
    # Quoting
    # ------------------------------------------------------------------ #

    def quote(self, contract: BinaryContract) -> Quote:
        try:
            return self._build_quote(contract)
        except Exception:
            return Quote(0.0, 1, 1.0, 1)  # always valid, zero margin, zero downside

    def _build_quote(self, contract: BinaryContract) -> Quote:
        theo = self.theo(contract)
        edge = self._half_spread(contract)
        centre = clamp(theo - self._skew(contract.contract_id), 0.0, 1.0)

        bid_c = min(max(int(math.floor((centre - edge) * 100 + 1e-9)), 0), 99)
        ask_c = min(max(int(math.ceil((centre + edge) * 100 - 1e-9)), 1), 100)
        if ask_c <= bid_c:
            ask_c = min(100, bid_c + 1)
            if ask_c <= bid_c:
                bid_c, ask_c = 99, 100

        bid_size = self._size(contract.contract_id, 1, bid_c / 100.0)
        ask_size = self._size(contract.contract_id, -1, ask_c / 100.0)
        if bid_size < 1:
            bid_c, bid_size = 0, 1
        if ask_size < 1:
            ask_c, ask_size = 100, 1
        if ask_c <= bid_c:
            bid_c, ask_c = 0, 100
        return Quote.from_cents(bid_c, bid_size, ask_c, ask_size)

    def _half_spread(self, contract: BinaryContract) -> float:
        theo = self.theo(contract)
        risk = clamp(2.0 * math.sqrt(max(theo * (1.0 - theo), 0.0)), 0.18, 1.0)
        edge = self.BASE_EDGE * risk
        edge += self.UNCERTAINTY_MULT * self.uncertainty(contract)
        edge += self._toxicity_edge()
        used = clamp(1.0 - self._free_margin() / max(self._initial_cash - self._reserve, 1e-9), 0.0, 1.0)
        edge += self.UTILISATION_EDGE * used * used
        return clamp(edge, self.MIN_EDGE, self.MAX_EDGE)

    def _skew(self, contract_id: int) -> float:
        net = self._position.get(contract_id, 0) - self._riskless.get(contract_id, 0)
        if net == 0:
            return 0.0
        return self.INVENTORY_SKEW * clamp(net / self._position_limit, -1.0, 1.0)

    def _size(self, contract_id: int, side: int, price: float) -> int:
        margin = price if side > 0 else 1.0 - price
        if margin <= 1e-9:
            # Provably riskless: cannot lose, costs no margin, so risk limits
            # do not apply.  Capping it only hands the free money to a rival.
            return max(1, int(self._max_quote * self.RISKLESS_SIZE_MULTIPLE))

        by_margin = int((self._quote_margin_fraction() * self._free_margin()) / margin)
        scale = self._capital_scale() * self._toxicity_size()
        room = int(self._position_limit * scale) - side * self._position.get(contract_id, 0)
        return max(0, min(by_margin, int(self._max_quote * scale), room))

    def _quote_margin_fraction(self) -> float:
        return clamp(3.0 / max(len(self._live), 1), 0.12, 0.55)

    # ------------------------------------------------------------------ #
    # Fill-or-kill
    # ------------------------------------------------------------------ #

    def respond_to_fok(self, contract: BinaryContract, order: FillOrKill) -> bool:
        try:
            return self._evaluate_fok(contract, order)
        except Exception:
            return False

    def _evaluate_fok(self, contract: BinaryContract, order: FillOrKill) -> bool:
        we_buy = order.side is Side.SELL  # they sell, we buy
        side = 1 if we_buy else -1
        margin = order.price if we_buy else 1.0 - order.price

        if order.size * margin > self.FOK_MARGIN_FRACTION * self._free_margin():
            return False
        cap = int(self._position_limit * self._capital_scale() * self._toxicity_size())
        if side * self._position.get(contract.contract_id, 0) + order.size > cap:
            return False

        centre = clamp(self.theo(contract) - self._skew(contract.contract_id), 0.0, 1.0)
        required = self._half_spread(contract)
        available = (centre - order.price) if we_buy else (order.price - centre)
        if available >= required:
            return True
        # An absolute threshold misprices low-margin trades: selling a 0.99
        # contract worth 0.956 risks 1c to make 3.4c -- a 340% return on the
        # capital committed -- and a flat cent threshold rejects it.
        return margin > 1e-9 and available > 0.0 and available / margin >= self.FOK_RETURN_ON_MARGIN

    # ------------------------------------------------------------------ #
    # Capital
    # ------------------------------------------------------------------ #

    def _free_margin(self) -> float:
        return max(0.0, self._balance - self._reserve)

    def _capital_scale(self) -> float:
        # Convex, not linear.  A linear brake still permits half size at half
        # capital, which is how a bad session becomes a bankrupt one.
        ratio = self._balance / self._initial_cash
        return clamp(ratio * ratio, 0.04, 1.0)

    def _realised_edge(self) -> float:
        if self._realised_volume < 12.0:
            return 0.0
        return self._realised_pnl / self._realised_volume

    def _toxicity_edge(self) -> float:
        edge = self._realised_edge()
        return 0.0 if edge >= 0 else min(-edge * self.TOXIC_EDGE_GAIN, self.TOXIC_EDGE_CAP)

    def _toxicity_size(self) -> float:
        edge = self._realised_edge()
        return clamp(1.0 + self.TOXIC_SIZE_GAIN * edge, self.TOXIC_SIZE_FLOOR, 1.0)

    def _settle(self, previous: dict[int, float]) -> None:
        live_ids = {c.contract_id for c in self._live}
        for cid in list(self._open):
            if cid in live_ids:
                continue
            contract = self._contracts.get(cid)
            trades = self._open.pop(cid, [])
            self._position.pop(cid, None)
            self._riskless.pop(cid, None)
            if contract is None:
                continue
            try:
                payoff = contract.payoff(self._values)
            except KeyError:
                continue
            for size, price in trades:
                self._balance += expiry_credit(size, payoff)
                self._realised_pnl += size * (payoff - price)
                self._realised_volume += abs(size)
        self.cash = self._balance

    def _rebuild_perturbations(self) -> None:
        inflation = 1.0 + 1.0 / math.sqrt(max(self._estimator.observations, 4))
        errors = {a: e * inflation for a, e in self._estimator.drift_errors.items()}
        self._perturbed = perturbed_models(
            self._model, errors, self._estimator.rate_error * inflation, self._estimator.vol_error
        )

    def _clear_caches(self) -> None:
        self._theo_cache.clear()
        self._uncertainty_cache.clear()
